//! One cloud run, one deadline, N independent instances. The coordinator only follows the
//! leader after startup. Model blocks flow directly between workers, even across restarts
//! of this server. The ledger owns cleanup from the very first provisioning request.

use std::sync::{Arc, OnceLock};
use std::thread;

use folo_client::Client;
use folo_data::{Dataset as _, LoadedDataset};

use super::{Exec, Halt, Outcome, Private, Release, Synced, failed, worker_run_name};
use crate::swarm::{Assignment, Peer};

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
            let dataset = &ds;
            let followers: Vec<_> = (1..size)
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
            Ok((lead, others))
        });
        self.launch_error = None;
        drop(ds);
        let ((client, synced), others) = prepared?;
        self.interrupted()?;
        self.check_balance()?;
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
                &Assignment { name: name.clone(), rank: i + 1, size, images, peers: vec![] },
            )?;
        }
        self.configure(&client, &Assignment { name, rank: 0, size, images, peers })?;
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
    pub(super) fn follower_lost(&self) -> bool {
        self.private.swarm_instances.iter().any(|id| {
            self.core
                .ledger
                .get(id)
                .ok()
                .and_then(|record| record.provider_ref)
                .and_then(|r| self.c.provider.state(&self.c.connection.values(), &r).ok())
                .is_some_and(|state| state.is_lost())
        })
    }
}
