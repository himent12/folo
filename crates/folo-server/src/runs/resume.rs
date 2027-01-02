//! Resuming a stopped or failed run locally or on a cloud connection, plus shared checkpoint validation.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use axum::http::StatusCode;
use folo_api::{BestEpoch, LogLevel, Run, RunCloud, RunEvent, RunStatus, TrainConfig};
use folo_vision::train::open_checkpoint;

use crate::engine;
use crate::error::{Error, Result};
use crate::store::AutoBatchOptions;
use crate::util::{delegate_methods, ensure, parse_rfc3339, unix_now};

use super::entry::status_event;
use super::{RunEntry, RunState, Runs, add_paused, best_from_ckpt, mark_resume, merge_best};

delegate_methods! {
    fn invalid_body(msg: impl Into<String>) -> Error => Error::new(StatusCode::UNPROCESSABLE_ENTITY, "invalid_body", msg);
}

fn resumable(st: &RunState, id: &str) -> Result<()> {
    ensure(!st.deleted, || Error::not_found("run", id))?;
    ensure(!st.file.run.status.is_active() && !st.claimed, || {
        Error::conflict("run_active", format!("run '{id}' is still active"))
    })?;
    ensure(st.file.run.status != RunStatus::Completed, || {
        Error::conflict("run_not_resumable", format!("run '{id}' already completed"))
            .hint("start a new run with `weights` set to its model to train further")
    })
}

fn remove_samples_after(run_dir: &Path, resume_epoch: u32) {
    if let Ok(entries) = std::fs::read_dir(run_dir.join("samples")) {
        for path in entries.flatten().map(|e| e.path()) {
            if path
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(|n| n.strip_prefix("epoch_")?.strip_suffix(".json")?.parse::<u32>().ok())
                .is_some_and(|e| e > resume_epoch)
            {
                let _ = std::fs::remove_file(&path);
            }
        }
    }
}

/// Result of validating a full training checkpoint for continuation or cloud preemption auto-resume.
pub(crate) struct ValidatedCheckpoint {
    pub resume_epoch: u32,
    pub epochs: Option<u32>,
    pub best: Option<BestEpoch>,
    pub auto_batch: AutoBatchOptions,
    pub arch: Option<String>,
}

/// Validates that `file` holds an incomplete, internally consistent training checkpoint (checking schedule,
/// `best.epoch`, and `patience` early stopping). Used by both `POST /api/runs` (`checkpoint`) and cloud resume.
pub(crate) fn validate_checkpoint(
    file: &folo_nn::io::ModelFile,
    checkpoint: &str,
    model_name: &str,
    run_epochs_cap: Option<u64>,
) -> Result<ValidatedCheckpoint> {
    let bad_weights = |msg: String| Error::new(StatusCode::UNPROCESSABLE_ENTITY, "invalid_weights", msg);
    let not_resumable = |msg: String| {
        Error::conflict("run_not_resumable", msg)
            .hint("start a new run with `weights` set to this model to train further")
    };
    let Some(ckpt) = file.checkpoint() else {
        return Err(bad_weights(format!(
            "model '{checkpoint}' ({model_name}) has no training state to continue"
        ))
        .hint(
            "name a full checkpoint (a run's last.folo), or start a new run with `weights` set to the model",
        ));
    };
    let ckpt_cfg = serde_json::from_value::<folo_vision::TrainConfig>(ckpt.train.clone()).ok();
    let done = ckpt.epoch;
    let sched_total = ckpt_cfg.as_ref().map_or(ckpt.sched.epochs, |c| ckpt.sched.epochs.min(c.epochs as u64));
    let total = run_epochs_cap.map_or(sched_total, |cap| sched_total.min(cap));
    if done > i64::MAX as u64 {
        return Err(bad_weights(format!(
            "checkpoint '{checkpoint}' ({model_name}) has an out-of-range epoch count ({done})"
        )));
    }
    if ckpt.best.fitness.is_some() && (ckpt.best.epoch < 0 || done == 0 || (ckpt.best.epoch as u64) >= done) {
        return Err(bad_weights(format!(
            "checkpoint '{checkpoint}' ({model_name}) has inconsistent best epoch {} for {done} completed epoch(s)",
            ckpt.best.epoch
        )));
    }
    if done >= total {
        return Err(not_resumable(format!(
            "checkpoint '{checkpoint}' ({model_name}) already completed ({done}/{total} epochs)"
        )));
    }
    if ckpt_cfg.as_ref().is_some_and(|c| folo_vision::train::early_stopped_at(done, &ckpt.best, c.patience)) {
        return Err(not_resumable(format!(
            "checkpoint '{checkpoint}' ({model_name}) already stopped early after epoch {done} (best epoch {})",
            ckpt.best.epoch + 1
        )));
    }
    let resume_epoch = done.min(u32::MAX as u64) as u32;
    let best = best_from_ckpt(ckpt.best, Some(resume_epoch));
    let auto_batch = ckpt_cfg
        .as_ref()
        .filter(|c| c.auto_batch)
        .map(|c| AutoBatchOptions { enabled: true, target_utilization: Some(c.auto_batch_target) })
        .unwrap_or_default();
    let cfg = &file.metadata().config;
    Ok(ValidatedCheckpoint {
        resume_epoch,
        epochs: u32::try_from(total).ok().filter(|&e| e > 0),
        best,
        auto_batch,
        arch: cfg.is_v2().then(|| format!("folo2-{}", cfg.scale)),
    })
}

impl Runs {
    /// Validates a `POST /api/runs` resume request against run `id`'s stored config.
    pub fn resume_config(
        &self,
        id: &str,
        fields: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<(Arc<RunEntry>, TrainConfig, Option<Option<u32>>)> {
        self.check_open()?;
        let e = self.get(id)?;
        let st = e.state.lock().unwrap();
        resumable(&st, id)?;
        let (stored, stored_auto) = (st.file.run.config.clone(), st.file.auto_batch);
        let stored_arch =
            crate::store::effective_arch(stored.arch, st.file.arch_override.as_deref()).to_string();
        let mut merged = serde_json::to_value(&stored).expect("configs serialize");
        let (mut extra_differ, mut max_preempt_retries_update) = (Vec::new(), None);
        if let Some(v) = fields.get("auto_batch").filter(|v| !v.is_null())
            && v.as_bool().ok_or_else(|| invalid_body("auto_batch: expected a boolean"))?
                != stored_auto.enabled
        {
            extra_differ.push("auto_batch");
        }
        for (k, v) in fields {
            match k.as_str() {
                "resume_run_id" | "auto_batch" => {}
                "name" if v.as_str() == Some("") => {}
                "max_preempt_retries" => {
                    max_preempt_retries_update = Some(if v.is_null() {
                        None
                    } else {
                        Some(v.as_u64().and_then(|n| u32::try_from(n).ok()).ok_or_else(|| {
                            invalid_body("max_preempt_retries: expected a non-negative integer")
                        })?)
                    });
                }
                "arch" if !v.is_null() => {
                    let s = v.as_str().ok_or_else(|| invalid_body("arch: expected a string"))?;
                    crate::store::parse_arch_override(s)?;
                    if s != stored_arch {
                        extra_differ.push("arch");
                    }
                    merged["arch"] = serde_json::to_value(stored.arch).expect("arch serializes");
                }
                "arch" | "auto_batch_target" if v.is_null() => {}
                "batch" if v.is_string() => {
                    let s = v.as_str().unwrap();
                    if s.eq_ignore_ascii_case("auto") {
                        if !stored_auto.enabled {
                            extra_differ.push("batch");
                        }
                    } else {
                        return Err(invalid_body(format!(
                            "batch: expected a positive integer in 1..=1024 or \"auto\", got {s:?}"
                        )));
                    }
                }
                "auto_batch_target" => {
                    let t = v.as_f64().ok_or_else(|| invalid_body("auto_batch_target: expected a number"))?;
                    let have_t = stored_auto
                        .target_utilization
                        .unwrap_or(folo_vision::train::DEFAULT_AUTO_BATCH_UTILIZATION);
                    if !stored_auto.enabled || (t - have_t).abs() > 1e-12 {
                        extra_differ.push("auto_batch_target");
                    }
                }
                _ => merged[k.as_str()] = v.clone(),
            }
        }
        let wanted: TrainConfig =
            serde_json::from_value(merged).map_err(|err| invalid_body(err.to_string()))?;
        let width = |c: &TrainConfig| c.compute.as_ref().map_or(1, |c| c.swarm_size);
        if width(&stored) != width(&wanted) {
            extra_differ.push("compute.swarm_size");
        }
        let (a, b) = (serde_json::to_value(&stored).unwrap(), serde_json::to_value(&wanted).unwrap());
        let (ao, bo) = (a.as_object().unwrap(), b.as_object().unwrap());
        let mut differ: Vec<&str> = Vec::new();
        for k in ao.keys().chain(bo.keys()).map(String::as_str) {
            if !matches!(k, "device" | "compute") && ao.get(k) != bo.get(k) && !differ.contains(&k) {
                differ.push(k);
            }
        }
        for k in extra_differ {
            if !differ.contains(&k) {
                differ.push(k);
            }
        }
        if !differ.is_empty() {
            return Err(Error::new(
                StatusCode::BAD_REQUEST,
                "invalid_config",
                format!("resuming keeps the run's config; {} differ(s) from it", differ.join(", ")),
            )
            .hint("omit the fields, or start a new run (with `weights` to start from this run's model)"));
        }
        if !Path::new(&st.file.dataset.path).exists() {
            return Err(Error::not_found("dataset", &st.file.dataset.id)
                .hint(format!("the run's dataset is gone from {}", st.file.dataset.path)));
        }
        if let Some(Some(n)) = max_preempt_retries_update {
            crate::store::check_max_preempt_retries(Some(n), wanted.compute.is_some())?;
        }
        drop(st);
        Ok((e, wanted, max_preempt_retries_update))
    }

    /// Resumes run `e` locally on this server.
    pub fn resume(self: &Arc<Self>, e: &Arc<RunEntry>, wanted: TrainConfig) -> Result<Run> {
        let device = engine::resolve(&wanted.device)?;
        if wanted.amp
            && let Err(err) = folo_vision::train::amp_available(device)
        {
            let mut err = engine::engine_error(err);
            err.body.hint = Some(
                "the run trained in mixed precision and resumes in it: resume it on a server with tensor cores \
                 (`folo serve --tensor-cores` / `folo mcp --tensor-cores` on a GPU that has them), or start a new \
                 f32 run with `weights` set to its model"
                    .into(),
            );
            return Err(err);
        }
        let (_, attempt) = self.restart(e, wanted, None, Some(None))?;
        self.enqueue(e, attempt)?;
        self.record(e)
    }

    pub(crate) fn resume_cloud(
        &self,
        e: &Arc<RunEntry>,
        wanted: TrainConfig,
        cloud: RunCloud,
        max_preempt_retries: Option<Option<u32>>,
    ) -> Result<Run> {
        Ok(self.restart(e, wanted, Some(cloud), max_preempt_retries)?.0)
    }

    pub(super) fn restart(
        &self,
        e: &Arc<RunEntry>,
        wanted: TrainConfig,
        cloud: Option<RunCloud>,
        max_preempt_retries: Option<Option<u32>>,
    ) -> Result<(Run, u64)> {
        let mut st = e.state.lock().unwrap();
        resumable(&st, &e.id)?;
        let last = e.dir.join("weights/last.folo");
        let has_last = last.is_file();
        let hybrid = wanted.device == "hybrid" || st.file.run.config.device == "hybrid";
        let ckpt = if has_last && (cloud.is_some() || hybrid) {
            // Validate under the run lock before marking the run queued. A
            // completed or corrupt local checkpoint must never cause a rental.
            let file = open_checkpoint(&last).map_err(|e| {
                engine::engine_error(e).hint("put a readable weights/last.folo back, or start a new run")
            })?;
            validate_checkpoint(&file, &e.id, &e.id, Some(st.file.run.epochs as u64))?;
            file.checkpoint().map(|c| (c.epoch, c.best))
        } else if has_last {
            engine::read_model_file(&last).ok().and_then(|f| f.checkpoint().map(|c| (c.epoch, c.best)))
        } else {
            None
        };
        let resume_epoch = if has_last {
            ckpt.map_or(st.file.epochs_done, |(ep, _)| ep.min(u32::MAX as u64) as u32)
        } else {
            0
        };
        let ckpt_best = ckpt.and_then(|(_, b)| best_from_ckpt(b, Some(resume_epoch)));
        e.apply_checkpoint_rollback(&mut st, resume_epoch, ckpt_best);
        st.claimed = cloud.is_some();
        let at = unix_now().floor();
        let file = &mut st.file;
        if file.run.started.is_some() {
            if let Some(since) =
                file.resumed_at.or_else(|| file.run.finished.as_deref().and_then(parse_rfc3339))
            {
                add_paused(&mut file.run, at - since);
            }
            file.resumed_at = Some(at);
        }
        if let Some(updated_retries) = max_preempt_retries {
            file.max_preempt_retries = updated_retries;
        }
        let r = &mut file.run;
        (r.config.device, r.config.compute, r.cloud) = (wanted.device, wanted.compute, cloud);
        (r.status, r.finished, r.error, r.error_code) = (RunStatus::Queued, None, None, None);
        (st.outcome, st.file.interrupted) = (None, false);
        let attempt = st.attempt;
        e.stop.store(false, Ordering::Relaxed);
        e.persist(&st);
        e.send(RunEvent::Status(status_event(&st.file.run)));
        let run = st.file.shown();
        drop(st);
        e.log(
            LogLevel::Info,
            if has_last {
                "resuming from weights/last.folo"
            } else {
                "no epoch finished before; starting over"
            },
        );
        Ok((run, attempt))
    }
}

impl RunEntry {
    /// The final checkpoint can be here before the controller has persisted the
    /// outcome (a local leader) or received the last metrics (a cloud swarm).
    /// Restore progress from the same schedule and early stopping checks used when
    /// accepting a continuation.
    pub(crate) fn recover_completed_checkpoint(&self) -> bool {
        let Ok(file) = engine::read_model_file(&self.dir.join("weights/last.folo")) else {
            return false;
        };
        let mut st = self.state.lock().unwrap();
        let cap = u64::from(st.file.run.epochs);
        if !validate_checkpoint(&file, &self.id, &self.id, Some(cap))
            .is_err_and(|e| e.body.code == "run_not_resumable")
        {
            return false;
        }
        let Some(c) = file.checkpoint().filter(|c| c.epoch > 0 && c.epoch <= cap) else {
            return false;
        };
        let epoch = c.epoch as u32;
        if st.file.epochs_done != epoch {
            self.apply_checkpoint_rollback(&mut st, epoch, best_from_ckpt(c.best, Some(epoch)));
            self.persist(&st);
        }
        true
    }

    /// The epoch and best epoch an automatic resume continues from, or why it cannot. Studio and Desktop recognise
    /// these two texts.
    pub(crate) fn resumable_checkpoint(&self) -> std::result::Result<(u32, Option<BestEpoch>), String> {
        let last = self.dir.join("weights/last.folo");
        if !last.is_file() {
            return Err("no synced checkpoint (weights/last.folo) is available to auto-resume from".into());
        }
        let run_epochs = self.state.lock().unwrap().file.run.epochs as u64;
        open_checkpoint(&last)
            .map_err(engine::engine_error)
            .and_then(|file| validate_checkpoint(&file, &self.id, &self.id, Some(run_epochs)))
            .map(|v| (v.resume_epoch, v.best))
            .map_err(|e| {
                let why = e.body.message;
                format!("no incomplete weights/last.folo is available to auto-resume from: {why}")
            })
    }

    fn apply_checkpoint_rollback(&self, st: &mut RunState, resume_epoch: u32, ckpt_best: Option<BestEpoch>) {
        mark_resume(&self.metrics_path(), resume_epoch);
        remove_samples_after(&self.dir, resume_epoch);
        let retained = super::history::read_metrics(&self.metrics_path());
        if resume_epoch != st.file.epochs_done {
            st.file.epochs_done = resume_epoch;
            st.file.last_metrics = retained
                .epochs
                .last()
                .filter(|ep| ep.epoch == resume_epoch)
                .map(|ep| super::entry::model_metrics(&ep.val));
        }
        let r = &mut st.file.run;
        r.epoch = resume_epoch;
        r.step = if resume_epoch == 0 {
            0
        } else {
            retained
                .steps
                .last()
                .filter(|s| s.epoch == resume_epoch)
                .map(|s| s.step)
                .unwrap_or_else(|| u64::from(resume_epoch).saturating_mul(r.steps_per_epoch))
        };
        r.best = (resume_epoch > 0)
            .then(|| merge_best(r.best.filter(|b| b.epoch <= resume_epoch), &retained.epochs, ckpt_best))
            .flatten();
        r.eta_s = None;
        st.tail.clear();
        st.attempt += 1;
    }

    pub(crate) fn rollback_to_checkpoint(&self, resume_epoch: u32, ckpt_best: Option<BestEpoch>) {
        let mut st = self.state.lock().unwrap();
        self.apply_checkpoint_rollback(&mut st, resume_epoch, ckpt_best);
        self.persist(&st);
    }
}

#[cfg(test)]
mod tests {
    use super::remove_samples_after;
    use crate::Store as _;
    use crate::runs::DatasetRef;
    use crate::runs::tests::{sample_run, test_runs, write_valid_checkpoint};
    use crate::store::AutoBatchOptions;
    use axum::http::StatusCode;
    use folo_api::{DatasetFormat, RunStatus, SyntheticDataset, TrainConfig};
    use folo_test_support::TestDir;

    fn map(v: serde_json::Value) -> serde_json::Map<String, serde_json::Value> {
        v.as_object().unwrap().clone()
    }

    #[test]
    fn remove_samples_after_prunes_only_epochs_past_resume_epoch() {
        let dir = TestDir::new("resume-prune-samples");
        let samples = dir.join("samples");
        std::fs::create_dir_all(&samples).unwrap();
        for name in ["epoch_001.json", "epoch_002.json", "epoch_003.json", "notes.txt"] {
            std::fs::write(samples.join(name), b"{}").unwrap();
        }
        remove_samples_after(&dir, 1);
        assert!(samples.join("epoch_001.json").is_file() && samples.join("notes.txt").is_file());
        assert!(!samples.join("epoch_002.json").exists() && !samples.join("epoch_003.json").exists());
    }

    #[test]
    fn resume_config_validates_auto_batch_fields_and_nulls() {
        let (dir, runs) = test_runs("resume-auto-batch-config");
        let ds_dir = dir.join("ds");
        std::fs::create_dir_all(&ds_dir).unwrap();
        let dataset = DatasetRef {
            id: "ds_1".into(),
            name: "d".into(),
            path: ds_dir.to_string_lossy().into_owned(),
            format: DatasetFormat::Yolo,
            classes: vec!["c".into()],
        };
        let cfg: TrainConfig =
            serde_json::from_value(serde_json::json!({ "dataset_id": "ds_1", "batch": 24 })).unwrap();
        let opts = crate::store::RunOptions {
            auto_batch: AutoBatchOptions { enabled: true, target_utilization: Some(0.75) },
            arch: None,
            max_preempt_retries: None,
        };
        let entry =
            runs.register_with_options(cfg, dataset, None, None, 0, "cpu".into(), None, opts).unwrap();
        entry.state.lock().unwrap().file.run.status = RunStatus::Stopped;
        let id = entry.id();

        for ok in [
            serde_json::json!({ "auto_batch": null, "auto_batch_target": null }),
            serde_json::json!({ "batch": 24, "auto_batch": true, "auto_batch_target": 0.75 }),
            serde_json::json!({ "batch": 24 }),
        ] {
            runs.resume_config(id, &map(ok)).unwrap();
        }
        for (bad, needle) in [
            (serde_json::json!({ "batch": 16 }), "batch"),
            (serde_json::json!({ "auto_batch": false }), "auto_batch"),
        ] {
            let err = runs.resume_config(id, &map(bad)).err().unwrap();
            assert_eq!(err.body.code, "invalid_config");
            assert!(err.body.message.contains(needle), "{}", err.body.message);
        }
        let err = runs.resume_config(id, &map(serde_json::json!({ "batch": "huge" }))).err().unwrap();
        assert_eq!((err.status, err.body.code.as_str()), (StatusCode::UNPROCESSABLE_ENTITY, "invalid_body"));

        // Optional schedule fields (`skip_serializing_if = "Option::is_none"`) catch mismatches both ways.
        for (bad, needle) in [
            (serde_json::json!({ "cos_lr": true }), "cos_lr"),
            (serde_json::json!({ "patience": 20 }), "patience"),
            (serde_json::json!({ "lrf": 0.05 }), "lrf"),
            (serde_json::json!({ "warmup_epochs": 1.5 }), "warmup_epochs"),
        ] {
            let err = runs.resume_config(id, &map(bad)).err().unwrap();
            assert_eq!(err.body.code, "invalid_config");
            assert!(err.body.message.contains(needle), "{}", err.body.message);
        }
        runs.resume_config(
            id,
            &map(serde_json::json!({ "cos_lr": null, "patience": null, "lrf": null, "warmup_epochs": null })),
        )
        .unwrap();
        runs.shutdown(None);
    }

    #[test]
    fn queued_auto_batch_run_cli_estimate_and_cloud_resume_rejection() {
        let dir = TestDir::new("real-store-auto-batch-cli-cloud");
        let store = crate::RealStore::open(dir.to_path_buf()).device("cpu");
        let ds = store
            .create_synthetic(SyntheticDataset {
                name: "ab".into(),
                images: 4,
                classes: vec!["circle".into()],
                imgsz: 64,
                seed: 1,
            })
            .unwrap();
        let cfg: TrainConfig = serde_json::from_value(serde_json::json!({
            "dataset_id": ds.id, "epochs": 1, "batch": 24, "imgsz": 64, "device": "cpu"
        }))
        .unwrap();
        let ab = AutoBatchOptions { enabled: true, target_utilization: Some(0.75) };

        let est_cli = store.estimate_run_with_auto_batch(cfg.clone(), ab).unwrap().cli.unwrap();
        for flag in ["--batch 24", "--set auto_batch=true", "--auto-batch-target 0.75"] {
            assert!(est_cli.contains(flag), "{est_cli}");
        }

        let dataset = DatasetRef {
            id: ds.id.clone(),
            name: ds.name.clone(),
            path: ds.path.clone(),
            format: ds.format,
            classes: ds.classes.clone(),
        };
        let opts = crate::store::RunOptions { auto_batch: ab, arch: None, max_preempt_retries: None };
        let unqueued = store
            .runs_for_test()
            .register_with_options(cfg, dataset, None, None, 0, "cpu".into(), None, opts)
            .unwrap();
        assert!(!unqueued.dir().join("config.json").exists());
        let cli = store.run_cli(unqueued.id()).unwrap().cli;
        for flag in ["--batch 24", "--set auto_batch=true", "--auto-batch-target 0.75"] {
            assert!(cli.contains(flag), "{cli}");
        }

        unqueued.state.lock().unwrap().file.run.status = RunStatus::Stopped;
        let cloud_fields = map(serde_json::json!({
            "device": "auto",
            "compute": { "connection_id": "cc_missing", "offer_id": "off_1", "max_hours": 1.0 }
        }));
        let err = store.resume_run(unqueued.id(), &cloud_fields).unwrap_err();
        assert_eq!(err.body.code, "invalid_config");
        assert!(err.body.message.contains("auto_batch"), "{}", err.body.message);

        // A hybrid run reads its checkpoint before anything is rented: one that was cut short is named.
        let last = unqueued.dir().join("weights/last.folo");
        std::fs::create_dir_all(last.parent().unwrap()).unwrap();
        std::fs::write(&last, 64u64.to_le_bytes()).unwrap();
        let mut hybrid = unqueued.state.lock().unwrap().file.run.config.clone();
        hybrid.device = "hybrid".into();
        let err = store.runs_for_test().restart(&unqueued, hybrid, None, None).err().unwrap();
        assert_eq!(
            (err.status, err.body.code.as_str()),
            (StatusCode::UNPROCESSABLE_ENTITY, "invalid_weights")
        );
        for part in ["weights/last.folo is damaged", "copy it again"] {
            assert!(err.body.message.contains(part), "{}", err.body.message);
        }
        assert_eq!(unqueued.state.lock().unwrap().file.run.status, RunStatus::Stopped);
        store.shutdown();
    }

    #[test]
    fn a_finished_checkpoint_never_goes_to_the_cloud() {
        let (_dir, runs) = test_runs("resume-cloud-finished");
        let e = sample_run(&runs, "finished");
        runs.stop(e.id()).unwrap();
        write_valid_checkpoint(&e.dir.join("weights/last.folo"), 5, 4, 0.4);
        let before = e.run();
        let cloud = serde_json::from_value(serde_json::json!({
            "connection_id": "c_1", "provider": "runpod", "phase": "provisioning", "max_hours": 1.0,
            "offer": { "id": "a100", "gpu": "A100", "gpu_count": 1, "vram_bytes": 80u64 << 30, "availability": "high" }
        }))
        .unwrap();
        let err = runs.restart(&e, before.config.clone(), Some(cloud), None).err().unwrap();
        assert_eq!(err.body.code, "run_not_resumable");
        assert_eq!(e.run(), before);
        assert!(e.resumable_checkpoint().unwrap_err().contains("already completed (5/5 epochs)"));
        runs.shutdown(None);
    }

    #[test]
    fn validate_checkpoint_ignores_f32_overflowing_fitness() {
        let dir = TestDir::new("resume-validate-f32-overflow");
        let path = dir.join("last.folo");
        write_valid_checkpoint(&path, 2, 0, 1e100);
        let file = crate::engine::read_model_file(&path).unwrap();
        let validated = super::validate_checkpoint(&file, "m_1", "last", Some(5)).unwrap();
        assert_eq!((validated.resume_epoch, validated.best), (2, None));
    }
}
