//! FIFO world training queue, worker thread, stop handling, and clean shutdown.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use axum::http::StatusCode;
use folo_api::{LogLevel, RunStatus, WorldEvent, WorldRun, WorldTrainConfig};
use folo_data::world::{LoadedWorldDataset, WorldDataset as DataWorldDataset, infer_flip_action_map};

use crate::cloud::{self, WorldJob};
use crate::engine;
use crate::error::{Error, Result};
use crate::index::write_atomic;
use crate::util::{fnv1a, unique_id, unix_now};

use super::super::{
    default_world_run_name, err_invalid_config, err_invalid_dataset, err_model_not_found, err_run_not_active,
    err_run_not_found, validate_latent_size, validate_world_train_config,
};
use super::{INTERRUPTED, WorldRunEntry, WorldRunFile, WorldRuns, now, shutting_down};

pub(super) struct QueuedWorldRun {
    pub(super) entry: Arc<WorldRunEntry>,
    pub(super) dataset: Arc<LoadedWorldDataset>,
    pub(super) vae_path: Option<PathBuf>,
}

pub(super) struct Queue {
    pub(super) runs: VecDeque<QueuedWorldRun>,
    pub(super) shutdown: bool,
}

impl Queue {
    pub(super) fn position(&self, id: &str) -> Option<u32> {
        self.runs.iter().position(|item| item.entry.id == id).map(|i| i as u32 + 1)
    }
}

impl WorldRuns {
    /// Validates, persists, and enqueues a new world training run.
    ///
    /// Keeps the opened [`LoadedWorldDataset`] snapshot attached to the queued item so unregistering
    /// the dataset afterward never breaks an already-accepted run.
    pub fn create(self: &Arc<Self>, mut config: WorldTrainConfig) -> Result<WorldRun> {
        if self.queue.lock().unwrap_or_else(|p| p.into_inner()).shutdown {
            return Err(shutting_down());
        }
        validate_world_train_config(&config)?;
        let (ds, loaded) = self.datasets.open_dataset(&config.dataset_id)?;
        if loaded.train.is_empty() {
            return Err(err_invalid_dataset(format!("world dataset '{}' has no training episodes", ds.id)));
        }
        if config.flip_augment && infer_flip_action_map(&loaded.manifest.action_space).is_none() {
            return Err(err_invalid_config(
                "flip_augment: horizontal flip augmentation could not be inferred for this dataset's action space",
            ));
        }
        let vae_snapshot_bytes = if let Some(ref vae_id) = config.vae_id {
            let (path, vae_meta) = self.resolve_vae(vae_id)?;
            validate_latent_size(config.resolved_size(), &vae_meta.vae)?;
            let bytes = std::fs::read(&path).map_err(|e| {
                if e.kind() == std::io::ErrorKind::NotFound {
                    err_model_not_found(vae_id)
                } else {
                    Error::io(format!("reading {}: {e}", path.display()))
                }
            })?;
            Some(bytes)
        } else {
            None
        };
        if config.name.trim().is_empty() {
            config.name = default_world_run_name(&ds.name, config.arch);
        }

        if let Some(compute) = config.compute.clone() {
            let cloud = self.cloud.clone().ok_or_else(|| {
                Error::new(
                    StatusCode::NOT_IMPLEMENTED,
                    "not_supported",
                    "cloud compute is not configured on this server",
                )
            })?;
            let (connected, offer) = cloud.target(&compute)?;
            let dev_desc = format!("{} at {}", offer.gpu, connected.provider.info().name);
            let run_cloud = cloud::run_cloud(&compute, &connected, offer);

            let entry = {
                let mut list = self.list.write().unwrap_or_else(|p| p.into_inner());
                if self.queue.lock().unwrap_or_else(|p| p.into_inner()).shutdown {
                    return Err(shutting_down());
                }
                let seed = fnv1a(config.name.as_bytes()) ^ unix_now().to_bits();
                let id = unique_id("wrun", seed, |cand| {
                    list.iter().any(|e| e.id == cand) || self.dir.join(cand).exists()
                });
                let dir = self.dir.join(&id);
                std::fs::create_dir_all(&self.dir)
                    .map_err(|e| Error::io(format!("creating {}: {e}", self.dir.display())))?;
                std::fs::create_dir(&dir)
                    .map_err(|e| Error::io(format!("creating {}: {e}", dir.display())))?;

                let run = WorldRun {
                    id: id.clone(),
                    name: config.name.clone(),
                    status: RunStatus::Queued,
                    epochs: config.epochs,
                    config,
                    created: now(),
                    started: None,
                    finished: None,
                    epoch: 0,
                    step: 0,
                    steps_per_epoch: 0,
                    eta_s: None,
                    best: None,
                    device: dev_desc,
                    model_id: None,
                    error: None,
                    error_code: None,
                    queue_position: None,
                    dataset_name: Some(ds.name.clone()),
                    cloud: Some(run_cloud),
                    has_checkpoint: false,
                    has_best: false,
                };
                let file = WorldRunFile { run, dataset_path: ds.path };
                let entry = Arc::new(WorldRunEntry::new(id, dir.clone(), file));
                {
                    let mut st = entry.state.lock().unwrap_or_else(|p| p.into_inner());
                    st.claimed = true;
                    if let Err(err) = entry.persist_checked(&st) {
                        let _ = std::fs::remove_dir_all(&dir);
                        return Err(err);
                    }
                }
                list.push(entry.clone());
                entry
            };

            let job = WorldJob { entry: entry.clone(), dataset: loaded, dataset_name: ds.name, connected };
            if let Err(err) = cloud.start_world(job) {
                entry.log(LogLevel::Error, err.body.message.clone());
                entry.finish_outcome(
                    RunStatus::Failed,
                    Some(err.body.message.clone()),
                    Some(err.body.code.clone()),
                );
                return Err(err);
            }
            return Ok(entry.run());
        }

        let device = engine::resolve(&config.device)?;
        if config.amp {
            folo_vision::train::amp_available(device).map_err(engine::engine_error)?;
        }
        let dev_desc = engine::describe(device);

        // Start the worker before touching disk or the registry so spawn failures leave no orphan state.
        self.ensure_worker()?;

        let (entry, pos, out) = {
            let mut list = self.list.write().unwrap_or_else(|p| p.into_inner());
            let seed = fnv1a(config.name.as_bytes()) ^ unix_now().to_bits();
            let id = unique_id("wrun", seed, |cand| {
                list.iter().any(|e| e.id == cand) || self.dir.join(cand).exists()
            });
            let dir = self.dir.join(&id);
            std::fs::create_dir_all(&self.dir)
                .map_err(|e| Error::io(format!("creating {}: {e}", self.dir.display())))?;
            std::fs::create_dir(&dir).map_err(|e| Error::io(format!("creating {}: {e}", dir.display())))?;

            let run = WorldRun {
                id: id.clone(),
                name: config.name.clone(),
                status: RunStatus::Queued,
                epochs: config.epochs,
                config,
                created: now(),
                started: None,
                finished: None,
                epoch: 0,
                step: 0,
                steps_per_epoch: 0,
                eta_s: None,
                best: None,
                device: dev_desc,
                model_id: None,
                error: None,
                error_code: None,
                queue_position: None,
                dataset_name: Some(ds.name),
                cloud: None,
                has_checkpoint: false,
                has_best: false,
            };
            let file = WorldRunFile { run, dataset_path: ds.path };
            let entry = Arc::new(WorldRunEntry::new(id, dir.clone(), file));

            // Canonical lock order: list -> entry.state -> queue.
            let enqueue = {
                let st = entry.state.lock().unwrap_or_else(|p| p.into_inner());
                let vae_path = if let Some(ref bytes) = vae_snapshot_bytes {
                    let vae_dest = dir.join("weights").join("vae.folo");
                    write_atomic(&vae_dest, bytes)
                        .map_err(|e| Error::io(format!("snapshotting VAE to {}: {e}", vae_dest.display())))
                        .map(|()| Some(vae_dest))
                } else {
                    Ok(None)
                };
                match vae_path {
                    Err(err) => Err(err),
                    Ok(vae_path) => {
                        if let Err(err) = entry.persist_checked(&st) {
                            Err(err)
                        } else {
                            let mut q = self.queue.lock().unwrap_or_else(|p| p.into_inner());
                            if q.shutdown {
                                Err(shutting_down())
                            } else {
                                q.runs.push_back(QueuedWorldRun {
                                    entry: entry.clone(),
                                    dataset: loaded,
                                    vae_path,
                                });
                                let pos = q.runs.len() as u32;
                                let mut out = st.file.run.clone();
                                out.queue_position = Some(pos);
                                Ok((pos, out))
                            }
                        }
                    }
                }
            };

            match enqueue {
                Ok((pos, out)) => {
                    list.push(entry.clone());
                    (entry, pos, out)
                }
                Err(err) => {
                    let _ = std::fs::remove_dir_all(&dir);
                    return Err(err);
                }
            }
        };

        entry.log(LogLevel::Info, format!("queued (position {pos})"));
        self.wake.notify_all();
        Ok(out)
    }

    fn ensure_worker(self: &Arc<Self>) -> Result<()> {
        let mut started = self.worker.lock().unwrap_or_else(|p| p.into_inner());
        if *started {
            return Ok(());
        }
        let me = self.clone();
        std::thread::Builder::new()
            .name("folo-world-runs".into())
            .spawn(move || me.work())
            .map_err(|e| Error::internal(format!("could not start the world training worker: {e}")))?;
        *started = true;
        Ok(())
    }

    fn work(self: Arc<Self>) {
        loop {
            let item = {
                let mut q = self.queue.lock().unwrap_or_else(|p| p.into_inner());
                let item = loop {
                    if q.shutdown {
                        return;
                    }
                    if let Some(next) = q.runs.pop_front() {
                        break next;
                    }
                    q = self.wake.wait(q).unwrap_or_else(|p| p.into_inner());
                };
                *self.active.lock().unwrap_or_else(|p| p.into_inner()) = Some(item.entry.clone());
                item
            };
            let claimed = {
                let mut st = item.entry.state.lock().unwrap_or_else(|p| p.into_inner());
                if st.file.run.status == RunStatus::Queued && !st.deleted && !st.claimed {
                    st.claimed = true;
                    true
                } else {
                    false
                }
            };
            if claimed {
                self.execute_run(&item.entry, item.dataset, item.vae_path);
            }
            *self.active.lock().unwrap_or_else(|p| p.into_inner()) = None;
            self.idle.notify_all();
        }
    }

    /// Requests a stop on a queued or running world run (`409 world_run_not_active` if finished).
    pub fn stop(&self, id: &str) -> Result<WorldRun> {
        let e = self.get_entry(id)?;
        let mut st = e.state.lock().unwrap_or_else(|p| p.into_inner());
        if st.deleted {
            return Err(err_run_not_found(id));
        }
        match st.file.run.status {
            RunStatus::Queued if !st.claimed => {
                // Canonical lock order: entry.state -> queue.
                self.queue.lock().unwrap_or_else(|p| p.into_inner()).runs.retain(|x| x.entry.id != id);
                e.finish(&mut st, RunStatus::Stopped, None, None);
                let out = st.file.run.clone();
                drop(st);
                e.log(LogLevel::Info, "stopped before training started");
                Ok(out)
            }
            RunStatus::Queued | RunStatus::Running => {
                e.stop.store(true, Ordering::Release);
                st.file.run.status = RunStatus::Stopping;
                e.persist(&st);
                e.broadcast(&WorldEvent::Status(WorldRunEntry::status_event(&st.file.run)));
                let out = st.file.run.clone();
                drop(st);
                e.log(LogLevel::Info, "stop requested; stopping after current batch");
                Ok(out)
            }
            RunStatus::Stopping => Ok(st.file.run.clone()),
            s => {
                let s_name = serde_json::to_value(s)
                    .ok()
                    .and_then(|v| v.as_str().map(String::from))
                    .unwrap_or_default();
                Err(err_run_not_active(id, &s_name))
            }
        }
    }

    /// Stops queued and active world runs cleanly on shutdown.
    pub fn shutdown(&self, wait: Option<Duration>) {
        let queued: Vec<QueuedWorldRun> = {
            let mut q = self.queue.lock().unwrap_or_else(|p| p.into_inner());
            q.shutdown = true;
            q.runs.drain(..).collect()
        };
        self.wake.notify_all();
        for item in queued {
            let e = item.entry;
            let mut st = e.state.lock().unwrap_or_else(|p| p.into_inner());
            if st.file.run.status == RunStatus::Queued && !st.deleted {
                e.finish(&mut st, RunStatus::Stopped, None, Some(INTERRUPTED.to_string()));
            }
        }
        let active = self.active.lock().unwrap_or_else(|p| p.into_inner()).clone();
        if let Some(e) = active {
            e.stop.store(true, Ordering::Release);
        }
        for e in self.entries() {
            if e.run().status.is_active() {
                e.stop.store(true, Ordering::Release);
            }
        }
        if let Some(wait) = wait {
            let t0 = Instant::now();
            let mut a = self.active.lock().unwrap_or_else(|p| p.into_inner());
            while a.is_some() && t0.elapsed() < wait {
                a = self.idle.wait_timeout(a, Duration::from_millis(50)).unwrap_or_else(|p| p.into_inner()).0;
            }
        }
    }
}
