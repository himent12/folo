//! One cloud run, one deadline, N independent instances. The coordinator only follows the
//! leader after startup. Model blocks flow directly between workers, even across restarts
//! of this server. The ledger owns cleanup from the very first provisioning request.

use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use folo_client::Client;
use folo_data::{Dataset as _, LoadedDataset};

use super::{Exec, Halt, Outcome, Private, Release, Synced, failed, worker_run_name};
use crate::swarm::{Assignment, Peer};

type Probe = mpsc::Receiver<folo_cloud::Result<Option<String>>>;

// After the final reduction, the local trainer can finish validation and
// publish its checkpoints while the watcher is stopping the rental.
fn hybrid_outcome(result: Result<Outcome, Halt>, halt: Option<Halt>) -> Result<Outcome, Halt> {
    if result.as_ref().is_ok_and(|outcome| outcome.status == folo_api::RunStatus::Completed) {
        return result;
    }
    halt.map_or(result, Err)
}

/// Periodic supervision is independent of the foreground worker and checkpoint polls.
struct Supervision {
    next: Instant,
    pending: Option<Probe>,
    missed: u32,
    suspect: Option<String>,
}

impl Supervision {
    fn new(interval: Duration) -> Self {
        Self { next: Instant::now() + interval, pending: None, missed: 0, suspect: None }
    }
}

impl Release {
    /// A failed launch or panic can happen before the coordinator has learned all the
    /// instance IDs. Include every live record for the run, also after a process restart.
    /// Start the leader's release alongside the followers so no slow deletion keeps
    /// other paid runtimes alive.
    pub(super) fn release_together<T>(&self, leader: impl FnOnce() -> T) -> T {
        if !self.entry.run().config.compute.is_some_and(|c| c.swarm_size > 1) {
            return leader();
        }
        let members = self.core.ledger.list_without_pruning();
        thread::scope(|scope| {
            for record in &members {
                if record.run_id.as_deref() == Some(self.entry.id())
                    && record.status.is_alive()
                    && self.instance.as_deref() != Some(record.id.as_str())
                {
                    scope.spawn(|| {
                        self.terminate_instance(
                            &record.id,
                            "releasing a Colab swarm worker",
                            "released",
                            "a swarm worker",
                        );
                    });
                }
            }
            leader()
        })
    }
}

impl Exec {
    pub(super) fn hybrid(&self) -> bool {
        self.entry.run().config.device == "hybrid"
    }

    pub(super) fn swarm_size(&self) -> usize {
        self.entry.run().config.compute.map_or(1, |c| c.swarm_size as usize)
    }

    pub(super) fn check_balance(&self) -> Result<(), Halt> {
        self.c
            .provider
            .check_swarm_balance(&self.c.connection.values())
            .map_err(|e| failed(e.code(), e.message))
    }

    // At most one read-only probe per watcher. It owns only a provider connection and
    // runtime references. Releasing the paid group never waits for a provider read,
    // and late replies cannot mutate this run or the next attempt.
    fn probe(&self, balance: bool) -> Probe {
        let c = self.c.clone();
        let refs: Vec<_> = self
            .private
            .swarm_instances
            .iter()
            .filter_map(|id| self.core.ledger.get(id).ok()?.provider_ref)
            .collect();
        let (tx, rx) = mpsc::sync_channel(1);
        thread::spawn(move || {
            let values = c.connection.values();
            if balance && let Err(e) = c.provider.check_swarm_balance(&values) {
                let _ = tx.send(Err(e));
                return;
            }
            let missing = thread::scope(|scope| {
                let probes: Vec<_> = refs
                    .iter()
                    .map(|r| scope.spawn(|| c.provider.state(&values, r).ok()?.is_lost().then(|| r.clone())))
                    .collect();
                probes.into_iter().find_map(|p| p.join().expect("Colab state probe"))
            });
            let _ = tx.send(Ok(missing));
        });
        rx
    }

    pub(super) fn training_monitor(&self) -> Self {
        let mut monitor = self.follower();
        monitor.private.instance_id.clone_from(&self.private.instance_id);
        monitor.private.swarm_instances.clone_from(&self.private.swarm_instances);
        // The sole rental in a hybrid run must be probed as a follower.
        if self.hybrid() {
            monitor.private.swarm_instances.extend(monitor.private.instance_id.take());
        }
        monitor.private.preemptions = self.private.preemptions;
        monitor
    }

    pub(super) fn watch_training(
        &self,
        client: &Client,
        run_id: &str,
        done: mpsc::Receiver<()>,
        reason: &OnceLock<Halt>,
    ) {
        let t = &self.core.tuning;
        let mut watch = Supervision::new(t.swarm_check_every);
        let tick = t.poll.min(Duration::from_millis(250));
        while let Err(RecvTimeoutError::Timeout) = done.recv_timeout(tick) {
            if self.core.halt.is_on()
                || self.entry.run().cloud.is_some_and(|c| c.phase == folo_api::CloudPhase::Collecting)
            {
                return;
            }
            if !self.is_stopping() && !self.past_deadline() {
                let Some(halt) = self.supervise_swarm(&mut watch) else { continue };
                let _ = reason.set(halt);
            }
            // The coordinator may be inside a slow metrics request. Signal the leader
            // independently. The coordinator still retries and drains the final files.
            let stop = format!("/runs/{}/stop", folo_client::encode(run_id));
            let _ = client.until(Instant::now() + Duration::from_secs(5)).post_empty::<folo_api::Run>(&stop);
            return;
        }
    }

    /// Return a reason to stop *after* draining the leader's metrics and final checkpoints.
    fn supervise_swarm(&self, watch: &mut Supervision) -> Option<Halt> {
        if Instant::now() < watch.next {
            return None;
        }
        let t = &self.core.tuning;
        let pending = watch.pending.get_or_insert_with(|| self.probe(true));
        let reply = match pending.try_recv() {
            Ok(reply) => reply,
            Err(mpsc::TryRecvError::Empty) => return None,
            Err(mpsc::TryRecvError::Disconnected) => {
                return Some(failed("cloud_sync_failed", "Colab supervision failed"));
            }
        };
        watch.pending = None;
        let missing = match reply {
            Ok(missing) => {
                watch.missed = 0;
                missing
            }
            Err(e) if e.kind == folo_cloud::ErrorKind::Unavailable && watch.missed < 3 => {
                watch.missed += 1;
                if watch.missed == 1 {
                    self.warn("Colab balance temporarily unavailable. Retrying while following training.");
                }
                watch.next = Instant::now() + (t.poll * (1 << watch.missed)).min(Duration::from_secs(8));
                return None;
            }
            Err(e) => {
                self.warn("Colab paid balance exhausted or unverifiable. Stopping and collecting weights.");
                return Some(failed(e.code(), e.message));
            }
        };
        if missing.is_some() && missing == watch.suspect {
            let msg = "a Colab swarm worker disappeared";
            self.warn("Colab confirmed a worker is gone. Stopping and collecting weights.");
            return Some(self.preempt_or_lost(true, msg.into(), msg.into()));
        }
        watch.suspect = missing;
        watch.next = Instant::now() + if watch.suspect.is_some() { t.poll } else { t.swarm_check_every };
        None
    }

    /// The coordinator outlives every scoped helper. It alone writes cloud.json and
    /// changes the public phase, progress, and primary instance ID.
    fn follower(&self) -> Self {
        Self {
            core: self.core.clone(),
            entry: self.entry.clone(),
            c: self.c.clone(),
            fingerprint: self.fingerprint.clone(),
            private: Private { deadline: self.private.deadline, ..Default::default() },
            dir: self.dir.clone(),
            queued_at: None,
            copy_failed: None,
            damaged_copies: 0,
            copying: None,
            coordinator_lock: None,
            launch_error: self.launch_error.clone(),
        }
    }

    fn prepare_worker(
        &mut self,
        ds: &LoadedDataset,
        owner: Option<&mut Release>,
    ) -> Result<(Client, Synced), Halt> {
        let prepare = || {
            let endpoint = self.provision(ds, owner)?;
            let client = self.boot(endpoint)?;
            let synced = self.sync(&client, ds)?;
            Ok((client, synced))
        };
        prepare().inspect_err(|e: &Halt| {
            let _ = self.launch_error.as_ref().expect("preparing group").set(e.clone());
        })
    }

    // Even a cancellable provider can have a request in flight. Release the rest of
    // the group independently of that request, before the launch threads are joined.
    fn watch_launch(&self, done: mpsc::Receiver<()>) -> Vec<String> {
        let mut claimed = Vec::new();
        while let Err(RecvTimeoutError::Timeout) = done.recv_timeout(Duration::from_millis(100)) {
            if self.phase_now() == folo_api::CloudPhase::Training {
                break;
            }
            if let Err(halt) = self.interrupted() {
                let reason = self.launch_error.as_ref().expect("preparing group").get_or_init(|| halt);
                let members = self.core.ledger.list_without_pruning();
                thread::scope(|scope| {
                    for record in &members {
                        if record.run_id.as_deref() == Some(self.entry.id()) && record.status.is_alive() {
                            // Claim atomically before deletion. A manual termination
                            // that won the race must still block automatic replacement.
                            if matches!(reason, Halt::Preempted(_))
                                && self.core.ledger.begin_release(&record.id).unwrap_or(false)
                            {
                                claimed.push(record.id.clone());
                            }
                            scope.spawn(|| {
                                // Release and the reaper retry unconfirmed or late allocations.
                                let _ = self.core.terminate_once(&record.id);
                            });
                        }
                    }
                });
                break;
            }
        }
        claimed
    }

    fn configure(&self, client: &Client, assignment: &Assignment) -> Result<(), Halt> {
        // Never surface response bodies from a request containing peer credentials.
        self.retry_worker(
            "configuring the Colab swarm",
            true,
            || client.post::<_, bool>("/swarm", assignment),
            || Ok(None),
        )
        .map_err(|err| match err {
            Halt::Failed(_) => failed("cloud_sync_failed", "a Colab worker rejected the swarm assignment"),
            other => other,
        })?;
        Ok(())
    }

    pub(super) fn start_swarm(&mut self, release: &mut Release, ds: LoadedDataset) -> Result<Outcome, Halt> {
        let size = self.swarm_size();
        let images = ds.train.len();
        if images < size {
            return Err(failed(
                "invalid_dataset",
                format!("a {size}-worker swarm needs at least {size} training images"),
            ));
        }
        self.interrupted()?;
        self.check_balance()?;
        self.ensure_deadline()?;
        let devices = if self.hybrid() {
            if size != 2 {
                return Err(failed("invalid_config", "hybrid training requires two workers"));
            }
            if self.core.tuning.require_gpu {
                let gpu =
                    crate::engine::resolve("gpu:0").map_err(|e| failed(&e.body.code, e.body.message))?;
                if self.entry.run().config.amp {
                    folo_vision::train::amp_available(gpu).map_err(|e| failed(e.code(), e.summary()))?;
                }
            }
            "one local GPU and one paid Colab GPU".to_string()
        } else {
            format!("{size} paid Colab GPU runtimes")
        };
        self.info(format!(
            "starting {devices} for one model, {images} training images per epoch, {} total wall time",
            self.hours()
        ));
        self.launch_error = Some(Arc::new(OnceLock::new()));
        // Keep watching through the last balance check and the launch of every
        // trainer. A slow provider call must not keep the group alive on shutdown.
        let (started, claimed) = thread::scope(|scope| {
            let monitor = self.follower();
            let (completion, done) = mpsc::channel();
            let watcher = scope.spawn(move || monitor.watch_launch(done));
            let started = self.launch_group(release, ds, size, images);
            drop(completion);
            (started, watcher.join().expect("swarm launch supervisor"))
        });
        // Release still owns cleanup and accounting. Recovery checks for manual
        // termination only on instances the supervisor did not release itself.
        self.private.instance_id.take_if(|id| claimed.contains(id));
        self.private.swarm_instances.retain(|id| !claimed.contains(id));
        if let Some(halt) = self.launch_error.take().and_then(|first| first.get().cloned()) {
            // The final POST can return successfully after the watcher cancelled
            // startup. Never hand that already-released group to restart recovery.
            return Err(match halt {
                Halt::LetGo => Halt::Stopped("server shutdown during Colab swarm startup".into()),
                other => other,
            });
        }
        let (client, digest) = started?;
        if self.hybrid() {
            let digest =
                digest.ok_or_else(|| failed("cloud_sync_failed", "missing hybrid dataset digest"))?;
            self.train_hybrid(images, digest)
        } else {
            self.train(&client)
        }
    }

    fn launch_group(
        &mut self,
        release: &mut Release,
        ds: LoadedDataset,
        size: usize,
        images: usize,
    ) -> Result<(Client, Option<[u8; 32]>), Halt> {
        // In hybrid mode the primary rental is rank 1. Only the controller
        // needs the peer's endpoint, so it never exposes a local listener.
        let hybrid = self.hybrid();
        let rentals = if hybrid { 1 } else { size };
        let ((client, synced), others) = thread::scope(|scope| {
            let dataset = &ds;
            let followers: Vec<_> = (1..rentals)
                .map(|_| {
                    let mut worker = self.follower();
                    scope.spawn(move || {
                        let (client, synced) = worker.prepare_worker(dataset, None)?;
                        Ok((worker, client, synced))
                    })
                })
                .collect();
            let lead = self.prepare_worker(dataset, Some(release))?;
            let others = followers
                .into_iter()
                .map(|h| h.join().expect("swarm worker launch"))
                .collect::<Result<Vec<_>, Halt>>()?;
            Ok::<_, Halt>((lead, others))
        })?;
        drop(ds);
        self.interrupted()?;
        self.check_balance()?;
        self.interrupted()?;
        let budget_s = self.swarm_budget()?;
        let run = self.entry.run();
        let name = worker_run_name(&run.name, &run.id);
        let mut peers = Vec::with_capacity(others.len());
        for (i, (worker, peer, _)) in others.iter().enumerate() {
            let p = &worker.private;
            self.private.swarm_instances.push(p.instance_id.clone().expect("provisioned"));
            peers.push(Peer {
                url: p.worker_url.clone().expect("booted"),
                token: p.token.clone().expect("provisioned"),
            });
            worker.configure(
                peer,
                &Assignment { name: name.clone(), rank: i + 1, size, images, budget_s, peers: vec![] },
            )?;
        }
        self.configure(
            &client,
            &Assignment { name, rank: usize::from(hybrid), size, images, budget_s, peers },
        )?;
        self.save();
        for (mut worker, peer, input) in others {
            worker.start_worker_run(&peer, input)?;
        }
        if !hybrid {
            self.info(format!(
                "all {size} GPUs ready. Each trains a distinct shard, GPU 1 validates and checkpoints"
            ));
        }
        let digest = synced.hybrid_digest;
        self.start_worker_run(&client, synced)?;
        Ok((client, digest))
    }

    fn swarm_budget(&mut self) -> Result<u64, Halt> {
        let remaining = self.ensure_deadline()?.as_secs_f64().ceil() as u64;
        Ok(remaining.clamp(1, folo_api::MAX_MAX_HOURS as u64 * 3600))
    }

    fn train_hybrid(&mut self, images: usize, digest: [u8; 32]) -> Result<Outcome, Halt> {
        use std::sync::atomic::{AtomicBool, Ordering};

        let worker = Arc::new(crate::SwarmWorker::new(!self.core.tuning.require_gpu));
        let peer = Peer {
            url: self.private.worker_url.clone().expect("booted"),
            token: self.private.token.clone().expect("provisioned"),
        };
        let run = self.entry.run();
        worker
            .configure(Assignment {
                name: run.config.name,
                rank: 0,
                size: 2,
                images,
                budget_s: self.swarm_budget()?,
                peers: vec![peer],
            })
            .map_err(|_| failed("cloud_sync_failed", "invalid hybrid worker assignment"))?;
        let device = if self.core.tuning.require_gpu { "gpu:0" } else { "cpu" };
        let stop = Arc::new(AtomicBool::new(false));
        let monitor = self.training_monitor();
        let (result, halt) = thread::scope(|scope| {
            let (completion, done) = mpsc::channel::<()>();
            let flag = stop.clone();
            let watcher = scope.spawn(move || {
                let t = &monitor.core.tuning;
                let mut watch = Supervision::new(t.swarm_check_every);
                while let Err(RecvTimeoutError::Timeout) =
                    done.recv_timeout(t.poll.min(Duration::from_millis(100)))
                {
                    let reason = monitor
                        .guard("hybrid training stopped", "during hybrid training")
                        .err()
                        .or_else(|| monitor.supervise_swarm(&mut watch));
                    if let Some(halt) = reason {
                        flag.store(true, Ordering::Relaxed);
                        if !matches!(halt, Halt::Preempted(_)) {
                            for id in &monitor.private.swarm_instances {
                                let _ = monitor.core.terminate_once(id);
                            }
                        }
                        return Some(halt);
                    }
                }
                None
            });
            let result = crate::runs::train::hybrid_trainer(&self.entry, &worker, device, stop, digest)
                .map_err(|(code, msg)| failed(&code, msg))
                .and_then(|mut trainer| {
                    let gpu = trainer.device();
                    self.entry.update(|r| {
                        r.device = format!("{} + Colab", crate::engine::describe(gpu));
                        r.steps_per_epoch = trainer.batches_per_epoch() as u64;
                        r.resolved = Some(trainer.resolved_train());
                    });
                    self.info("both GPUs ready. The local GPU validates and saves checkpoints");
                    let result = trainer.run();
                    drop(trainer);
                    crate::engine::release_gpu_memory(gpu);
                    result.map(|s| Outcome::plain(s.status)).map_err(|e| failed(e.code(), e.summary()))
                });
            drop(completion);
            (result, watcher.join().expect("hybrid supervisor"))
        });
        if halt.is_none() && result.is_err() && self.training_monitor().follower_lost()? {
            return Err(Halt::Preempted("the Colab follower disappeared".into()));
        }
        hybrid_outcome(result, halt)
    }

    /// Only replace a failed group when Colab confirms a peer disappeared. Configuration
    /// and training errors should never spend the user's retry budget on another group.
    pub(super) fn follower_lost(&self) -> Result<bool, Halt> {
        if self.private.swarm_instances.is_empty() {
            return Ok(false);
        }
        let t = &self.core.tuning;
        let until = Instant::now() + t.lost_grace.min(Duration::from_secs(15));
        let retries = self.entry.max_preempt_retries().unwrap_or(t.max_preemption_retries);
        let checkpoint_available = if self.hybrid() {
            self.dir.join("weights/last.folo").is_file()
        } else {
            self.private.synced.is_some()
        };
        // The tunnel can disappear before the provider stops reporting Running. Allow
        // three spaced rechecks only when another attempt could actually resume.
        for attempt in 0..=3 {
            if attempt > 0 {
                if Instant::now() >= until || self.private.preemptions >= retries || !checkpoint_available {
                    break;
                }
                self.wait(
                    (t.poll * (1 << (attempt - 1))).min(until.saturating_duration_since(Instant::now())),
                )?;
            }
            if self.core.halt.is_on() {
                return Err(Halt::LetGo);
            }
            if self.instance_ended() {
                return Err(self.lost_by_hand());
            }
            if self.is_stopping() || self.past_deadline() {
                break;
            }
            let probe = self.probe(false);
            if let Ok(Ok(Some(_))) = probe.recv_timeout(until.saturating_duration_since(Instant::now())) {
                return Ok(!self.is_stopping() && !self.past_deadline());
            }
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_api::RunStatus;

    #[test]
    fn only_a_completed_hybrid_run_overrides_a_late_halt() {
        for reason in [
            Halt::Stopped("deadline".into()),
            Halt::Preempted("follower lost".into()),
            failed("cloud_refused", "balance exhausted"),
            Halt::LetGo,
        ] {
            let done = Ok(Outcome::plain(RunStatus::Completed));
            assert!(
                hybrid_outcome(done, Some(reason.clone()))
                    .is_ok_and(|outcome| outcome.status == RunStatus::Completed)
            );
            let stopped = Ok(Outcome::plain(RunStatus::Stopped));
            assert!(hybrid_outcome(stopped, Some(reason)).is_err());
        }
    }
}
