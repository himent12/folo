//! Run registry: loading from disk, lookups, queue-annotated listings, deletion, and probe gating.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, RwLock, TryLockError};

use folo_api::{LogLevel, Run, RunStatus};

use crate::error::{Error, Result};
use crate::throughput::Throughput;

use super::entry::INTERRUPTED;
use super::history::reconcile;
use super::queue::followed_elsewhere;
use super::{Queue, RunEntry, RunFile, Runs};

fn run_active(id: &str) -> Error {
    Error::conflict("run_active", format!("run '{id}' is still active"))
        .hint(format!("stop it first (POST /api/runs/{id}/stop)"))
}

impl Runs {
    /// Loads runs under `dir`, reconciling any active local runs left behind by a previous process.
    pub fn open(dir: PathBuf, throughput: Arc<Throughput>) -> Arc<Runs> {
        let mut list = Vec::new();
        if let Ok(rd) = std::fs::read_dir(&dir) {
            let mut dirs: Vec<_> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
            dirs.sort();
            let mut files = Vec::new();
            for d in dirs {
                let path = d.join("run.json");
                let Ok(bytes) = std::fs::read(&path) else { continue };
                match serde_json::from_slice::<RunFile>(&bytes) {
                    Ok(f) => files.push((d, f.run.id.clone(), f)),
                    Err(e) => tracing::warn!("skipping {}: {e}", path.display()),
                }
            }
            for (d, mut file) in crate::util::one_per_id("run", files) {
                if file
                    .run
                    .resolved
                    .as_ref()
                    .is_none_or(|r| r.close_mosaic.is_none() || r.ema_decay.is_none())
                {
                    let from_config = std::fs::read(d.join("config.json"))
                        .ok()
                        .and_then(|b| serde_json::from_slice(&b).ok())
                        .and_then(|v| folo_vision::train::ResolvedOptim::from_run_config(&v));
                    match (&mut file.run.resolved, from_config) {
                        (Some(r), Some(c)) => {
                            r.close_mosaic = r.close_mosaic.or(c.close_mosaic);
                            if r.ema_decay.is_none() {
                                (r.ema_decay, r.ema_tau) = (c.ema_decay, c.ema_tau);
                            }
                        }
                        (r @ None, c) => *r = c,
                        _ => {}
                    }
                }
                if file.arch_override.is_none()
                    && let Some(arch) = crate::cli::recorded_arch(&d)
                    && arch.starts_with("folo2-")
                    && crate::store::check_arch_override(Some(&arch)).is_ok()
                {
                    file.arch_override = Some(arch);
                }
                file.run.queue_position = None;
                let e = RunEntry::new(file.run.id.clone(), d, file);
                {
                    let mut st = e.state.lock().unwrap();
                    if st.file.run.status.is_active() && st.file.run.config.compute.is_none() {
                        let was = st.file.run.status;
                        let by_client = was == RunStatus::Stopping && !st.file.interrupted;
                        reconcile(&mut st.file, &e.dir);
                        let code = (!by_client).then(|| INTERRUPTED.to_string());
                        e.finish_with_code(&mut st, RunStatus::Stopped, None, code);
                        drop(st);
                        e.log(
                            LogLevel::Warn,
                            match was {
                                RunStatus::Queued => {
                                    "the server stopped while the run waited in the queue; start it from its page in Studio"
                                }
                                _ if by_client => "the server stopped while the run was stopping; it is stopped now",
                                _ => {
                                    "the server stopped during training; resume the run from its page in Studio \
                                     (it continues from its last checkpoint)"
                                }
                            },
                        );
                    }
                }
                list.push(Arc::new(e));
            }
        }
        Arc::new(Runs {
            swarm: Default::default(),
            dir,
            list: RwLock::new(list),
            queue: Mutex::new(Queue { runs: VecDeque::new(), shutdown: false }),
            wake: Condvar::new(),
            active: Mutex::new(None),
            idle: Condvar::new(),
            worker: Mutex::new(false),
            gate: Mutex::new(()),
            throughput,
            activity: AtomicU64::new(0),
            hold: Arc::default(),
        })
    }

    /// Monotonic counter bumped whenever the worker starts or finishes a run.
    pub fn activity(&self) -> u64 {
        self.activity.load(Ordering::SeqCst)
    }

    /// True while any run is queued, training, or stopping.
    pub fn busy(&self) -> bool {
        !self.queue.lock().unwrap().runs.is_empty() || self.active.lock().unwrap().is_some()
    }

    /// Acquires exclusive device access for a benchmark probe (`409 run_active` if busy).
    pub fn probe_gate(&self) -> Result<MutexGuard<'_, ()>> {
        let busy = || {
            Error::conflict(
                "run_active",
                "a training run is queued or running; a probe now would measure both slower",
            )
            .hint("wait until it finishes (or stop it), then probe again")
        };
        let guard = match self.gate.try_lock() {
            Ok(g) => g,
            Err(TryLockError::WouldBlock) => {
                return Err(if self.busy() {
                    busy()
                } else {
                    Error::conflict("run_active", "another benchmark probe is running")
                        .hint("try again in a few seconds")
                });
            }
            Err(TryLockError::Poisoned(p)) => p.into_inner(),
        };
        if self.busy() {
            return Err(busy());
        }
        Ok(guard)
    }

    /// Looks up a run entry by `id`.
    pub fn get(&self, id: &str) -> Result<Arc<RunEntry>> {
        self.list
            .read()
            .unwrap()
            .iter()
            .find(|e| e.id == id)
            .cloned()
            .ok_or_else(|| Error::not_found("run", id))
    }

    /// Lists all run entries, newest first.
    pub fn entries(&self) -> Vec<Arc<RunEntry>> {
        let list = self.list.read().unwrap();
        let mut v: Vec<_> = list
            .iter()
            .enumerate()
            .map(|(i, e)| (e.state.lock().unwrap().file.run.created.clone(), i, e.clone()))
            .collect();
        v.sort_by(|a, b| (&b.0, b.1).cmp(&(&a.0, a.1)));
        v.into_iter().map(|(_, _, e)| e).collect()
    }

    /// Lists all runs, newest first, with a consistent queue-position snapshot.
    pub fn list(&self) -> Vec<Run> {
        let entries = self.entries();
        let states: Vec<_> = entries.iter().map(|e| e.state.lock().unwrap()).collect();
        let q = self.queue.lock().unwrap();
        entries
            .iter()
            .zip(&states)
            .filter(|(_, st)| !st.deleted)
            .map(|(e, st)| Run { queue_position: q.position(&e.id), ..st.file.shown() })
            .collect()
    }

    /// Returns run `id` with its current queue position.
    pub fn snapshot(&self, id: &str) -> Result<Run> {
        let e = self.get(id)?;
        self.record(&e)
    }

    pub(super) fn record(&self, e: &RunEntry) -> Result<Run> {
        let st = e.lock_live()?;
        let q = self.queue.lock().unwrap();
        Ok(Run { queue_position: q.position(&e.id), ..st.file.shown() })
    }

    pub(super) fn position(&self, id: &str) -> Option<u32> {
        self.queue.lock().unwrap().position(id)
    }

    /// Deletes a finished run or never-started queued local run and removes its folder.
    pub fn delete(&self, id: &str) -> Result<PathBuf> {
        let mut list = self.list.write().unwrap();
        let e = list.iter().find(|e| e.id == id).cloned().ok_or_else(|| Error::not_found("run", id))?;
        let mut st = e.state.lock().unwrap();
        let r = &st.file.run;
        let cloud = r.config.compute.is_some();
        if cloud && r.status.is_active() && !st.claimed {
            return Err(followed_elsewhere(id));
        }
        let never_started = !cloud && r.status == RunStatus::Queued && r.started.is_none() && !st.claimed;
        if (r.status.is_active() && !never_started) || st.claimed {
            return Err(run_active(id));
        }
        if never_started {
            let mut q = self.queue.lock().unwrap();
            if self.active.lock().unwrap().as_ref().is_some_and(|a| a.id == id) {
                return Err(run_active(id));
            }
            if q.remove_id(id) {
                Self::notify_queue(&q);
            }
        }
        st.deleted = true;
        list.retain(|x| x.id != id);
        drop(st);
        drop(list);
        if let Err(err) = std::fs::remove_dir_all(&e.dir) {
            tracing::warn!("removing {}: {err}", e.dir.display());
        }
        Ok(e.dir.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runs::tests::{sample_run, test_runs};
    use crate::store::{LogsQuery, MetricsQuery};
    use axum::http::StatusCode;

    #[test]
    fn delete_refuses_queued_run_being_started_by_worker() {
        let (_dir, runs) = test_runs("runs-delete-active-starting");
        let e = sample_run(&runs, "starting");
        *runs.active.lock().unwrap() = Some(e.clone());
        let err = runs.delete(e.id()).unwrap_err();
        assert_eq!((err.status, err.body.code.as_str()), (StatusCode::CONFLICT, "run_active"));
        assert!(e.dir.is_dir());

        *runs.active.lock().unwrap() = None;
        runs.delete(e.id()).unwrap();
        assert!(!e.dir.exists());
        runs.shutdown(None);
    }

    #[test]
    fn deleted_run_returns_not_found_across_reads_and_subscriptions() {
        let (_dir, runs) = test_runs("runs-deleted-reads");
        let e = sample_run(&runs, "race");
        let id = e.id().to_string();
        e.state.lock().unwrap().deleted = true;

        assert_eq!(runs.record(&e).unwrap_err().status, StatusCode::NOT_FOUND);
        assert_eq!(runs.snapshot(&id).unwrap_err().status, StatusCode::NOT_FOUND);
        assert_eq!(runs.subscribe(&id).err().unwrap().status, StatusCode::NOT_FOUND);
        assert_eq!(runs.subscribe_sse(&id).err().unwrap().status, StatusCode::NOT_FOUND);
        assert_eq!(runs.metrics(&id, &MetricsQuery::default()).unwrap_err().status, StatusCode::NOT_FOUND);
        assert_eq!(runs.logs(&id, &LogsQuery::last(10)).unwrap_err().status, StatusCode::NOT_FOUND);
        assert!(runs.list().is_empty());
        runs.shutdown(None);
    }

    #[test]
    fn stale_worker_cannot_claim_newer_or_cloud_resumed_attempt() {
        let (_dir, runs) = test_runs("runs-stale-attempt-claim");
        let e = sample_run(&runs, "race-attempt");
        let attempt0 = e.state.lock().unwrap().attempt;
        runs.stop(e.id()).unwrap();
        let cfg = e.run().config.clone();
        let (_, attempt1) = runs.restart(&e, cfg.clone(), None, None).unwrap();
        assert_eq!(attempt1, attempt0 + 1);

        runs.enqueue(&e, attempt0).unwrap();
        assert!(runs.queue.lock().unwrap().runs.is_empty() && !*runs.worker.lock().unwrap());
        assert!(!e.claim(attempt0) && e.claim(attempt1) && !e.claim(attempt1));

        {
            let mut st = e.state.lock().unwrap();
            (st.claimed, st.file.run.status) = (false, RunStatus::Stopped);
        }
        let cloud: folo_api::RunCloud = serde_json::from_value(serde_json::json!({
            "connection_id": "c_1", "provider": "runpod", "phase": "provisioning", "max_hours": 1.0,
            "offer": { "id": "a100", "gpu": "A100", "gpu_count": 1, "vram_bytes": 80u64 << 30, "price_per_hour": 1.0, "availability": "high" }
        }))
        .unwrap();
        let (_, attempt2) = runs.restart(&e, cfg, Some(cloud), None).unwrap();
        runs.enqueue(&e, attempt1).unwrap();
        runs.enqueue(&e, attempt2).unwrap();
        assert!(runs.queue.lock().unwrap().runs.is_empty() && !e.claim(attempt2));
        runs.shutdown(None);
    }

    #[test]
    fn open_backfills_missing_folo2_arch_override_from_recorded_config() {
        let (dir, runs) = test_runs("runs-open-v2-backfill");
        let e = sample_run(&runs, "legacy-v2");
        let id = e.id().to_string();
        let run_dir = e.dir.clone();
        runs.stop(&id).unwrap();
        runs.shutdown(None);
        // Simulate an older run.json lacking `arch_override` paired with a folo2 config.json.
        std::fs::write(
            run_dir.join("config.json"),
            serde_json::json!({ "train": { "arch": "folo2-s" } }).to_string(),
        )
        .unwrap();
        let reopened = Runs::open(
            dir.to_path_buf(),
            Arc::new(crate::throughput::Throughput::in_memory(Default::default())),
        );
        assert_eq!(reopened.get(&id).unwrap().arch_override().as_deref(), Some("folo2-s"));
        reopened.shutdown(None);
    }
}
