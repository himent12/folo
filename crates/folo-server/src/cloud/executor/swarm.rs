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

/// Periodic supervision is independent of the foreground worker and checkpoint polls.
pub(super) struct Supervision {
    next: Instant,
    missed: u32,
    suspect: Option<String>,
}

impl Supervision {
    pub(super) fn new(interval: Duration) -> Self {
        Self { next: Instant::now() + interval, missed: 0, suspect: None }
    }
}

impl Release {
    /// A failed launch or panic can happen before the coordinator has learned all the
    /// instance IDs. Include every live record for the run, also after a process restart.
    pub(super) fn release_followers(&self) {
        if !self.entry.run().config.compute.is_some_and(|c| c.swarm_size > 1) {
            return;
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
        });
    }
}

impl Exec {
    pub(super) fn swarm_size(&self) -> usize {
        self.entry.run().config.compute.map_or(1, |c| c.swarm_size as usize)
    }

    pub(super) fn check_balance(&self) -> Result<(), Halt> {
        self.c
            .provider
            .check_swarm_balance(&self.c.connection.values())
            .map_err(|e| failed(e.code(), e.message))
    }

    /// Check all followers together so a slow provider doesn't delay shutdown once per GPU.
    fn missing_follower(&self) -> Option<String> {
        let values = self.c.connection.values();
        thread::scope(|scope| {
            let probes: Vec<_> = self
                .private
                .swarm_instances
                .iter()
                .map(|id| {
                    scope.spawn(|| {
                        let r = self.core.ledger.get(id).ok()?.provider_ref?;
                        let state = self.c.provider.state(&values, &r).ok()?;
                        state.is_lost().then(|| id.clone())
                    })
                })
                .collect();
            probes.into_iter().find_map(|p| p.join().expect("Colab state probe"))
        })
    }

    /// Return a reason to stop *after* draining the leader's metrics and final checkpoints.
    pub(super) fn supervise_swarm(&self, watch: &mut Supervision) -> Option<Halt> {
        if self.private.swarm_instances.is_empty() || Instant::now() < watch.next {
            return None;
        }
        let t = &self.core.tuning;
        match self.c.provider.check_swarm_balance(&self.c.connection.values()) {
            Ok(()) => watch.missed = 0,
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
        }
        let missing = self.missing_follower();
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
    fn watch_launch(&self, done: mpsc::Receiver<()>) {
        while let Err(RecvTimeoutError::Timeout) = done.recv_timeout(Duration::from_millis(100)) {
            if let Err(halt) = self.interrupted() {
                let _ = self.launch_error.as_ref().expect("preparing group").set(halt);
                let members = self.core.ledger.list_without_pruning();
                thread::scope(|scope| {
                    for record in &members {
                        if record.run_id.as_deref() == Some(self.entry.id()) && record.status.is_alive() {
                            scope.spawn(|| {
                                // Release and the reaper retry unconfirmed or late allocations.
                                let _ = self.core.terminate_once(&record.id);
                            });
                        }
                    }
                });
                return;
            }
        }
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
        self.info(format!("starting {size} paid Colab GPU runtimes for one model, {images} training images per epoch, {} total wall time", self.hours()));
        self.launch_error = Some(Arc::new(OnceLock::new()));
        let prepared = thread::scope(|scope| {
            let monitor = self.follower();
            let (completion, done) = mpsc::channel();
            scope.spawn(move || monitor.watch_launch(done));
            let dataset = &ds;
            let followers: Vec<_> = (1..size)
                .map(|_| {
                    let mut worker = self.follower();
                    // Keep supervision alive if the leader or an earlier join exits with
                    // an error while this worker is still inside its provider request.
                    let guard = completion.clone();
                    scope.spawn(move || {
                        let _pending = guard;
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
            Ok((lead, others))
        });
        if let Some(halt) = self.launch_error.take().and_then(|first| first.get().cloned()) {
            return Err(halt);
        }
        drop(ds);
        let ((client, synced), others) = prepared?;
        self.interrupted()?;
        self.check_balance()?;
        let budget_s = self.ensure_deadline()?.as_secs_f64().ceil() as u64;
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
        self.configure(&client, &Assignment { name, rank: 0, size, images, budget_s, peers })?;
        self.save();
        for (mut worker, peer, input) in others {
            worker.start_worker_run(&peer, input)?;
        }
        self.info(format!(
            "all {size} GPUs ready. Each trains a distinct shard, GPU 1 validates and checkpoints"
        ));
        self.start_worker_run(&client, synced)?;
        self.train(&client)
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
        // The tunnel can disappear before the provider stops reporting Running. Allow
        // three spaced rechecks only when another attempt could actually resume.
        for attempt in 0..=3 {
            if attempt > 0 {
                if Instant::now() >= until
                    || self.private.preemptions >= retries
                    || self.private.synced.is_none()
                {
                    break;
                }
                self.wait(
                    (t.poll * (1 << (attempt - 1))).min(until.saturating_duration_since(Instant::now())),
                )?;
            }
            self.interrupted()?;
            if self.missing_follower().is_some() {
                return Ok(true);
            }
        }
        Ok(false)
    }
}
