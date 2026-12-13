//! Provisioning the instance (or recovering an active run across restarts) and booting its worker.

use std::path::Path;
use std::time::{Duration, Instant};

use folo_api::{CloudInstanceStatus, CloudPhase, Health, SystemResponse};
use folo_client::Client;
use folo_cloud::{ErrorKind, InstanceState, LaunchSpec, Values};
use folo_data::{Dataset as _, LoadedDataset};

use crate::cloud::state::Outcome;
use crate::cloud::{Connected, Core, files, worker};
use crate::util::rfc3339;

use super::{Endpoint, Exec, GONE_POLLS, GoneSince, Halt, Release, STATE_POLLS, disk_for, failed};

pub(crate) enum LaunchError {
    Unavailable(folo_cloud::Error),
    Rejected(folo_cloud::Error),
}

fn recover_launch_result(
    c: &Connected,
    values: &Values,
    spec: &LaunchSpec,
    launch: folo_cloud::Result<String>,
    warn: impl Fn(String),
) -> std::result::Result<String, LaunchError> {
    match launch {
        Ok(r) => Ok(r),
        Err(e) if e.kind == ErrorKind::Unavailable => match c.provider.find(values, &spec.name) {
            Ok(refs) if !refs.is_empty() => {
                warn(format!("the launch request failed ({e}), but the instance exists; using it"));
                for extra in &refs[1..] {
                    if let Err(e) = c.provider.terminate(values, extra) {
                        warn(format!("terminating the extra instance {extra}: {e}"));
                    }
                }
                Ok(refs[0].clone())
            }
            Ok(_) | Err(_) => Err(LaunchError::Unavailable(e)),
        },
        Err(e) => Err(LaunchError::Rejected(e)),
    }
}

pub(crate) fn launch_with_find_recovery(
    c: &Connected,
    values: &Values,
    spec: &LaunchSpec,
    warn: impl Fn(String),
) -> std::result::Result<String, LaunchError> {
    recover_launch_result(c, values, spec, c.provider.launch(values, spec), warn)
}

pub(crate) fn mark_instance_running(core: &Core, instance_id: Option<&str>) {
    if let Some(id) = instance_id {
        let _ = core.ledger.update(id, |i| {
            if i.status == CloudInstanceStatus::Starting {
                i.status = CloudInstanceStatus::Running;
            }
        });
        let _ = core.ledger.booted(id);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn wait_instance_running<E>(
    c: &Connected,
    values: &Values,
    provider_ref: &str,
    t0: Instant,
    timeout: Duration,
    poll: Duration,
    believe_after: Duration,
    gone: &mut GoneSince,
    interrupted: impl Fn() -> std::result::Result<(), E>,
    wait: impl Fn(Duration) -> std::result::Result<(), E>,
    boot_failed: impl Fn(String) -> E,
    timeout_msg: impl FnOnce() -> String,
) -> std::result::Result<(String, Option<String>), E> {
    loop {
        interrupted()?;
        match c.provider.state(values, provider_ref) {
            Ok(state) if gone.believed(&state, believe_after) => {
                interrupted()?;
                return Err(boot_failed("the instance stopped before it started".into()));
            }
            Ok(InstanceState::Running { url, tls_ca_pem }) => return Ok((url, tls_ca_pem)),
            Ok(_) | Err(_) => {}
        }
        if t0.elapsed() >= timeout {
            return Err(boot_failed(timeout_msg()));
        }
        wait(poll)?;
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn poll_worker_ready<E>(
    client: &Client,
    url: &str,
    c: &Connected,
    values: &Values,
    instance: Option<&str>,
    t0: Instant,
    timeout: Duration,
    poll: Duration,
    believe_after: Duration,
    gone: &mut GoneSince,
    interrupted: impl Fn() -> std::result::Result<(), E>,
    wait: impl Fn(Duration) -> std::result::Result<(), E>,
    boot_failed: impl Fn(String) -> E,
    timeout_msg: impl FnOnce(folo_client::Error) -> String,
    setup_failed_msg: impl FnOnce() -> String,
) -> std::result::Result<(Health, SystemResponse), E> {
    let mut asked = Instant::now();
    loop {
        interrupted()?;
        match client.get::<Health>("/health").and_then(|h| Ok((h, client.get::<SystemResponse>("/system")?)))
        {
            Ok(x) => return Ok(x),
            Err(e) if e.status.map(|s| s.as_u16()) == Some(401) => {
                return Err(boot_failed(format!("the worker at {url} rejected the token")));
            }
            Err(e) if t0.elapsed() >= timeout => return Err(boot_failed(timeout_msg(e))),
            Err(_) => {}
        }
        if let Some(r) = instance.filter(|_| asked.elapsed() >= poll * STATE_POLLS) {
            asked = Instant::now();
            if let Ok(state) = c.provider.state(values, r)
                && gone.believed(&state, believe_after)
            {
                interrupted()?;
                return Err(boot_failed(setup_failed_msg()));
            }
        }
        wait(poll)?;
    }
}

impl Exec {
    pub(super) fn start(&mut self, release: &mut Release) -> std::result::Result<Outcome, Halt> {
        let ds = self.open_dataset()?;
        if self.swarm_size() > 1 {
            return self.start_swarm(release, ds);
        }
        let endpoint = self.provision(&ds, Some(release))?;
        let client = self.boot(endpoint)?;
        let synced = self.sync(&client, &ds)?;
        drop(ds);
        self.start_worker_run(&client, synced)?;
        self.train(&client)
    }

    pub(super) fn recover(&mut self, release: &mut Release) -> std::result::Result<Outcome, Halt> {
        crate::runs::ensure_trailing_newline(&self.entry.metrics_path());
        crate::runs::ensure_trailing_newline(&self.dir.join("log.jsonl"));
        if let Some(o) = self.private.outcome.clone() {
            return Ok(o);
        }
        // The local trainer died with the controller. The only remote run is a
        // follower, which cannot finish or supply authoritative checkpoints.
        if self.hybrid() {
            if self.entry.recover_completed_checkpoint() {
                self.info("the local hybrid checkpoint completed training before the controller restarted");
                return Ok(Outcome::plain(folo_api::RunStatus::Completed));
            }
            return Err(Halt::Interrupted(self.phase_now()));
        }
        if self.private.recovering_preemption && self.private.instance_id.is_none() {
            let check = self
                .check_stop_or_deadline(
                    "stopped during preemption recovery; synced checkpoint weights/last.folo kept",
                    "during preemption recovery",
                )
                .and_then(|()| {
                    if self.entry.resumable_checkpoint().is_none() {
                        Err(failed("cloud_instance_lost", "server restarted during preemption recovery, but no incomplete weights/last.folo is available to resume from"))
                    } else {
                        Ok(())
                    }
                });
            if let Err(halt) = check {
                self.private.recovering_preemption = false;
                self.save();
                return Err(halt);
            }
            self.info("this server restarted during preemption recovery; continuing auto-resume from weights/last.folo");
            return self.start(release);
        }
        let phase = self.phase_now();
        let (Some(url), Some(_)) = (self.private.worker_url.clone(), &self.private.run_id) else {
            return Err(Halt::Interrupted(phase));
        };
        if phase < CloudPhase::Training {
            return Err(Halt::Interrupted(phase));
        }
        let (token, use_tls_ca) = match self.c.provider.fixed_endpoint(&self.c.connection.values()) {
            Some(e) => (e.token, true),
            None => (self.private.token.clone().unwrap_or_default(), false),
        };
        self.info("this server restarted: following the run on its worker again and fetching what it missed");
        let client = worker::client(&url, &token, use_tls_ca, self.private.tls_ca_pem.as_deref())
            .map_err(|e| failed("cloud_boot_failed", e))?;
        self.train(&client)
    }

    fn open_dataset(&mut self) -> std::result::Result<LoadedDataset, Halt> {
        let d = self.entry.dataset();
        let opts = folo_data::OpenOptions { format: crate::runs::data_format(d.format), verify_images: true };
        let ds = folo_data::open_with(Path::new(&d.path), &opts)
            .map_err(|e| failed("data_error", format!("opening the dataset {}: {e}", d.path)))?;
        if ds.train.is_empty() {
            return Err(failed("invalid_dataset", "the dataset has no training images"));
        }
        self.private.classes = ds.classes.clone();
        Ok(ds)
    }

    pub(super) fn provision(
        &mut self,
        ds: &LoadedDataset,
        mut release: Option<&mut Release>,
    ) -> std::result::Result<Endpoint, Halt> {
        let values = self.c.connection.values();
        if let Some(e) = self.c.provider.fixed_endpoint(&values) {
            return Ok(Endpoint::Fixed(e));
        }
        let (info, offer) = (self.c.provider.info(), self.offer());
        let compute = self.entry.run().config.compute.expect("a cloud run has compute");
        let len = folo_data::pack::packed_len(ds)
            .map_err(|e| failed("data_error", format!("measuring the dataset: {e}")))?;
        let disk_gb = compute.disk_gb.unwrap_or_else(|| disk_for(len));
        self.interrupted()?;
        self.info(format!("launching {} at {} ({disk_gb} GB disk)", offer.gpu, info.name));
        let token = files::random_hex(32).map_err(|e| failed("internal", e.to_string()))?;
        let remaining = self.ensure_deadline()?;
        let api_err = |e: crate::error::Error| failed(&e.body.code, e.body.message);
        let record = self
            .core
            .ledger
            .create(
                &self.c.connection.id,
                &info.id,
                self.entry.id(),
                &offer,
                self.private.deadline.map(rfc3339),
                Some(remaining),
            )
            .map_err(api_err)?;
        if let Err(e) = self.core.connected(&self.c.connection.id) {
            self.core.ledger.remove(&record.id);
            return Err(api_err(e));
        }
        if let Some(owner) = release.as_mut() {
            owner.arm(&record.id);
            self.entry.update_cloud(|c| c.instance_id = Some(record.id.clone()));
        }
        self.private.recovering_preemption = false;
        (self.private.instance_id, self.private.token) = (Some(record.id.clone()), Some(token.clone()));
        self.save();
        let spec = LaunchSpec {
            name: record.name.clone(),
            offer_id: offer.id.clone(),
            disk_gb,
            token,
            lifetime_s: remaining.as_secs().max(1),
            worker_base_url: folo_cloud::worker_base_url(&values, env!("CARGO_PKG_VERSION")),
        };
        let launch = if compute.swarm_size > 1 {
            self.c.provider.launch_swarm_worker(&values, &spec, &|| self.interrupted().is_err())
        } else {
            self.c.provider.launch(&values, &spec)
        };
        // Keep the ledger armed for allocations that might still appear after cancellation.
        if compute.swarm_size > 1 && matches!(&launch, Err(e) if e.kind == ErrorKind::Unavailable) {
            self.interrupted()?;
        }
        let provider_ref = match recover_launch_result(&self.c, &values, &spec, launch, |m| self.warn(m)) {
            Ok(r) => r,
            Err(LaunchError::Unavailable(e)) => return Err(failed(e.code(), e.message)),
            Err(LaunchError::Rejected(e)) => {
                self.core.ledger.remove(&record.id);
                if let Some(owner) = release {
                    owner.disarm();
                    self.entry.update_cloud(|c| c.instance_id = None);
                }
                if compute.swarm_size > 1 {
                    self.interrupted()?;
                }
                return Err(failed(e.code(), e.message));
            }
        };
        let record = self
            .core
            .ledger
            .update(&record.id, |i| {
                i.provider_ref = Some(provider_ref.clone());
                if i.status == CloudInstanceStatus::Launching {
                    i.status = CloudInstanceStatus::Starting;
                }
            })
            .map_err(api_err)?;
        if !matches!(record.status, CloudInstanceStatus::Starting) {
            let _ = self
                .core
                .ledger
                .update(&record.id, |i| (i.status, i.ended) = (CloudInstanceStatus::Terminating, None));
            // The cancellation sweep may have run before the provider returned this ID.
            let _ = self.core.terminate_once(&record.id);
            return Err(self.lost_by_hand());
        }
        self.interrupted()?;
        Ok(Endpoint::Instance(provider_ref))
    }

    pub(super) fn boot(&mut self, endpoint: Endpoint) -> std::result::Result<Client, Halt> {
        let provisioned = matches!(endpoint, Endpoint::Instance(_));
        let timeout = if !provisioned {
            self.core.tuning.remote_boot_timeout
        } else if self.swarm_size() > 1 {
            // A checkout with no published worker may need a cold source build.
            self.core.tuning.boot_timeout * 4
        } else {
            self.core.tuning.boot_timeout
        };
        let boot_failed = |m: String| failed("cloud_boot_failed", m);
        let minutes = |d: Duration| {
            if d.as_secs() >= 120 {
                format!("{} minutes", d.as_secs() / 60)
            } else {
                format!("{} s", d.as_secs())
            }
        };
        let (t0, values, believe_after) =
            (Instant::now(), self.c.connection.values(), self.core.tuning.poll * GONE_POLLS);
        let mut gone = GoneSince::default();
        let (url, tls_ca_pem, token, instance) = match endpoint {
            Endpoint::Fixed(e) => {
                self.phase(CloudPhase::Booting, format!("connecting to the FOLO server at {}", e.url));
                self.arm_deadline();
                (e.url, None, e.token, None)
            }
            Endpoint::Instance(r) => {
                self.phase(CloudPhase::Booting, "waiting for the instance to start");
                let (url, tls_ca_pem) = wait_instance_running(
                    &self.c,
                    &values,
                    &r,
                    t0,
                    timeout,
                    self.core.tuning.poll,
                    believe_after,
                    &mut gone,
                    || self.interrupted(),
                    |d| self.wait(d),
                    boot_failed,
                    || format!("the instance did not start within {}", minutes(timeout)),
                )?;
                self.info(format!(
                    "the instance runs; it installs FOLO (a few minutes), then its worker answers at {url}"
                ));
                (url, tls_ca_pem, self.private.token.clone().unwrap_or_default(), Some(r))
            }
        };
        let client =
            worker::client(&url, &token, !provisioned, tls_ca_pem.as_deref()).map_err(boot_failed)?;
        let (health, system) = poll_worker_ready(
            &client,
            &url,
            &self.c,
            &values,
            instance.as_deref(),
            t0,
            timeout,
            self.core.tuning.poll,
            believe_after,
            &mut gone,
            || self.interrupted(),
            |d| self.wait(d),
            boot_failed,
            |e| format!("the worker at {url} did not answer within {} ({e})", minutes(timeout)),
            || self.setup_failed(&values),
        )?;
        if self.swarm_size() > 1 && !system.features.iter().any(|f| f == crate::swarm::PROTOCOL) {
            return Err(boot_failed(
                "the Colab worker lacks the required swarm protocol. Install a matching FOLO build".into(),
            ));
        }
        let cfg = &self.entry.run().config;
        let has_sched_overrides = cfg.cos_lr.is_some()
            || cfg.patience.is_some()
            || cfg.lrf.is_some()
            || cfg.warmup_epochs.is_some();
        worker::check(
            &system,
            &health.version,
            provisioned && self.core.tuning.require_gpu,
            cfg.amp,
            self.entry.arch_override().is_some(),
            has_sched_overrides,
        )
        .map_err(boot_failed)?;
        mark_instance_running(&self.core, self.private.instance_id.as_deref());
        let device = system.capabilities.map_or_else(|| "its default device".into(), |c| c.device);
        self.info(format!("the worker answers: FOLO {} training on {device}", health.version));
        self.private.worker_url = Some(url);
        self.private.tls_ca_pem = tls_ca_pem;
        self.save();
        Ok(client)
    }

    fn setup_failed(&self, values: &Values) -> String {
        format!(
            "the instance stopped before its worker answered: its setup failed, and it terminated itself. It \
             installs FOLO from {} (the connection's worker download URL names another place); the instance's log \
             at {} says which step failed",
            folo_cloud::worker_base_url(values, env!("CARGO_PKG_VERSION")),
            self.c.provider.info().name
        )
    }
}
