//! Cloud world-model training executor: provisions an instance (or connects to a remote FOLO server),
//! streams the world dataset tar via `/api/uploads` (`kind: world_dataset`), starts a remote world run
//! (`POST /api/world/runs`), mirrors live SSE events (`GET /api/world/runs/{id}/events`) and filmstrip
//! samples, downloads trained `.folo` weights back, and releases the instance via a panic-safe RAII guard.

use std::ops::ControlFlow;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use folo_api::{
    CloudInstanceStatus, CloudOffer, CloudPhase, FEATURE_WORLD_MODELS, Health, LogLevel, RunStatus,
    StatusEvent, SystemResponse, TransferProgress, WorldEvent, WorldRun, WorldRunMetrics,
};
use folo_client::Client;
use folo_client::sse::SseEnd;
use folo_client::transfer::{self, Control, TransferError};
use folo_cloud::{ErrorKind, InstanceState, LaunchSpec};
use folo_data::world::{LoadedWorldDataset, WorldDataset as _, pack_world, packed_world_len};

use super::executor::{GoneSince, disk_for, ended_in, size, sum_instance_costs, worker_run_name};
use super::files::{self, RunLock};
use super::state::Outcome;
use super::{Connected, Core, worker};
use crate::util::{fnv1a, rfc3339, unix_now};
use crate::world::runs::{WorldRunEntry, is_valid_sample_id, world_run_model_id};

const PROGRESS_EVERY: Duration = Duration::from_secs(1);
const COST_EVERY: Duration = Duration::from_secs(60);
const ATTEMPTS: u32 = 5;
const GONE_POLLS: u32 = 10;
const STATE_POLLS: u32 = 5;

pub(crate) struct WorldJob {
    pub entry: Arc<WorldRunEntry>,
    pub dataset: Arc<LoadedWorldDataset>,
    pub dataset_name: String,
    pub connected: Connected,
}

pub(crate) fn spawn(core: Arc<Core>, job: WorldJob, lock: RunLock) -> std::io::Result<JoinHandle<()>> {
    std::thread::Builder::new().name(format!("folo-cloud-world-{}", job.entry.id())).spawn(move || {
        let entry = job.entry.clone();
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            WorldExec::new(core, job, lock).drive();
        }));
        if res.is_err() {
            let msg = "the cloud world run panicked (a bug); its instance was released";
            entry.log(LogLevel::Error, msg);
            entry.finish_outcome(RunStatus::Failed, Some(msg.into()), Some("internal".into()));
        }
    })
}

enum WorldHalt {
    Stopped(String),
    Failed(Outcome),
}

fn failed(code: &str, message: impl Into<String>) -> WorldHalt {
    WorldHalt::Failed(Outcome::failed(code, message))
}

enum Endpoint {
    Fixed(folo_cloud::Endpoint),
    Instance(String),
}

struct MirrorEnd {
    remote: Option<WorldRun>,
    terminal_status: Option<StatusEvent>,
    time_up: bool,
}

struct WorldRelease {
    core: Arc<Core>,
    entry: Arc<WorldRunEntry>,
    instance: Option<String>,
    done: bool,
}

impl WorldRelease {
    fn new(core: Arc<Core>, entry: Arc<WorldRunEntry>) -> Self {
        Self { core, entry, instance: None, done: false }
    }
    fn arm(&mut self, id: &str) {
        self.instance = Some(id.to_string());
    }
    fn disarm(&mut self) {
        self.instance = None;
    }
    fn finish(mut self) {
        self.release();
    }

    fn release(&mut self) {
        if std::mem::replace(&mut self.done, true) {
            return;
        }
        self.entry.update_cloud(|c| {
            c.ended_in = ended_in(c.ended_in, c.phase);
            (c.unanswered_since, c.phase, c.progress) = (None, CloudPhase::Releasing, None);
        });
        if let Some(id) = self.instance.take() {
            self.entry.log(LogLevel::Info, "terminating the instance");
            let wait = if self.core.halt.is_on() { Duration::ZERO } else { self.core.tuning.release_wait };
            match self.core.terminate_within(&id, wait) {
                Ok(i) if !i.status.is_alive() => {
                    let cost = i.cost_usd.map_or(String::new(), |c| format!("; it cost about ${c:.2}"));
                    self.entry.log(LogLevel::Info, format!("terminated the instance{cost}"));
                    let total = sum_instance_costs(&self.core, &[], Some(&id));
                    self.entry.update_cloud(|c| c.cost_usd = total);
                }
                Ok(i) => {
                    let why = i.error.as_deref().unwrap_or("the provider has not confirmed it");
                    self.entry.log(
                        LogLevel::Warn,
                        format!(
                            "the instance is not terminated yet ({why}); FOLO keeps trying in the background"
                        ),
                    );
                }
                Err(e) => {
                    self.entry.log(
                        LogLevel::Warn,
                        format!(
                            "terminating the instance: {}; check GET /api/cloud/instances",
                            e.body.message
                        ),
                    );
                }
            }
        }
        self.entry.update_cloud(|c| c.phase = CloudPhase::Released);
    }
}

impl Drop for WorldRelease {
    fn drop(&mut self) {
        self.release();
    }
}

struct WorldExec {
    core: Arc<Core>,
    entry: Arc<WorldRunEntry>,
    dataset: Arc<LoadedWorldDataset>,
    dataset_name: String,
    c: Connected,
    dir: PathBuf,
    instance_id: Option<String>,
    token: Option<String>,
    deadline: Option<f64>,
    _lock: RunLock,
}

impl WorldExec {
    fn new(core: Arc<Core>, job: WorldJob, lock: RunLock) -> Self {
        let dir = job.entry.dir().to_path_buf();
        Self {
            core,
            entry: job.entry,
            dataset: job.dataset,
            dataset_name: job.dataset_name,
            c: job.connected,
            dir,
            instance_id: None,
            token: None,
            deadline: None,
            _lock: lock,
        }
    }

    fn info(&self, msg: impl Into<String>) {
        self.entry.log(LogLevel::Info, msg);
    }
    fn warn(&self, msg: impl Into<String>) {
        self.entry.log(LogLevel::Warn, msg);
    }

    fn emit_progress(&self, shown: &mut Option<Instant>, p: TransferProgress, total: u64) {
        if shown.is_none_or(|t| t.elapsed() >= PROGRESS_EVERY) || p.done_bytes >= total {
            self.entry.update_cloud(|c| c.progress = Some(p));
            *shown = Some(Instant::now());
        }
    }

    fn offer(&self) -> CloudOffer {
        self.entry.run().cloud.map(|c| c.offer).expect("a cloud world run has its offer")
    }

    fn limit(&self) -> Duration {
        let hours = self.entry.run().config.compute.map_or(folo_api::DEFAULT_MAX_HOURS, |c| c.max_hours);
        self.core.tuning.max_run.unwrap_or(Duration::from_secs_f64(hours as f64 * 3600.0))
    }

    fn hours(&self) -> String {
        match self.core.tuning.max_run {
            Some(d) => format!("{:.1} s", d.as_secs_f64()),
            None => format!("{} h", self.entry.run().config.compute.map_or(0.0, |c| c.max_hours)),
        }
    }

    fn arm_deadline(&mut self) {
        let dl = unix_now() + self.limit().as_secs_f64();
        self.deadline = Some(dl);
        self.entry.update_cloud(|c| c.deadline = Some(rfc3339(dl)));
    }

    fn past_deadline(&self) -> bool {
        self.deadline.is_some_and(|d| unix_now() >= d)
    }

    fn is_stopping(&self) -> bool {
        self.entry.stop_requested() || self.entry.run().status == RunStatus::Stopping
    }

    fn wait(&self, d: Duration) -> std::result::Result<(), WorldHalt> {
        if self.core.halt.pause(d) {
            Err(WorldHalt::Stopped("stopped because the server is shutting down".into()))
        } else {
            Ok(())
        }
    }

    fn instance_state(&self) -> Option<InstanceState> {
        let provider_ref = self.core.ledger.get(self.instance_id.as_ref()?).ok()?.provider_ref?;
        self.c.provider.state(&self.c.connection.values(), &provider_ref).ok()
    }

    fn instance_ended(&self) -> bool {
        let Some(id) = &self.instance_id else { return false };
        self.core.ledger.get(id).is_ok_and(|i| {
            matches!(
                i.status,
                CloudInstanceStatus::Terminating
                    | CloudInstanceStatus::Terminated
                    | CloudInstanceStatus::Lost
            )
        })
    }

    fn phase(&self, phase: CloudPhase, message: impl Into<String>) {
        let cost = sum_instance_costs(&self.core, &[], self.instance_id.as_deref());
        self.entry.update_cloud(|c| (c.phase, c.progress, c.cost_usd) = (phase, None, cost.or(c.cost_usd)));
        self.info(message);
    }

    fn interrupted(&self) -> std::result::Result<(), WorldHalt> {
        if self.core.halt.is_on() {
            return Err(WorldHalt::Stopped("stopped because the server is shutting down".into()));
        }
        if self.instance_ended() {
            return Err(failed(
                "cloud_instance_lost",
                "the instance was terminated by hand before the world run ended",
            ));
        }
        if self.is_stopping() {
            return Err(WorldHalt::Stopped("stopped before the worker trained".into()));
        }
        if self.past_deadline() {
            return Err(WorldHalt::Stopped(format!(
                "the time limit of {} ended the world run before it trained",
                self.hours()
            )));
        }
        Ok(())
    }

    fn drive(mut self) {
        transfer::remove_partial(&self.dir.join("weights"));
        let mut release = WorldRelease::new(self.core.clone(), self.entry.clone());
        let outcome = match self.run(&mut release) {
            Ok(o) => o,
            Err(WorldHalt::Stopped(why)) => {
                self.info(why);
                Outcome::plain(RunStatus::Stopped)
            }
            Err(WorldHalt::Failed(o)) => {
                self.entry.log(LogLevel::Error, o.error.clone().unwrap_or_default());
                o
            }
        };
        release.finish();
        self.entry.finish_outcome(outcome.status, outcome.error, outcome.error_code);
    }

    fn run(&mut self, release: &mut WorldRelease) -> std::result::Result<Outcome, WorldHalt> {
        let endpoint = self.provision(release)?;
        let client = self.boot(endpoint)?;
        let remote_dataset_id = self.sync(&client)?;
        let remote_run_id = self.start_worker_run(&client, remote_dataset_id)?;
        let end = self.mirror_until_done(&client, &remote_run_id)?;
        self.collect(&client, &remote_run_id, end)
    }

    fn provision(&mut self, release: &mut WorldRelease) -> std::result::Result<Endpoint, WorldHalt> {
        let values = self.c.connection.values();
        if let Some(e) = self.c.provider.fixed_endpoint(&values) {
            return Ok(Endpoint::Fixed(e));
        }
        let (info, offer) = (self.c.provider.info(), self.offer());
        let compute = self.entry.run().config.compute.expect("cloud world run has compute");
        let len = packed_world_len(&self.dataset)
            .map_err(|e| failed("data_error", format!("measuring world dataset: {e}")))?;
        let disk_gb = compute.disk_gb.unwrap_or_else(|| disk_for(len));
        self.interrupted()?;
        self.info(format!("launching {} at {} ({disk_gb} GB disk)", offer.gpu, info.name));
        let token = files::random_hex(32).map_err(|e| failed("internal", e.to_string()))?;
        self.arm_deadline();
        let remaining = self.limit();
        let api_err = |e: crate::error::Error| failed(&e.body.code, e.body.message);
        let record = self
            .core
            .ledger
            .create(
                &self.c.connection.id,
                &info.id,
                self.entry.id(),
                &offer,
                self.deadline.map(rfc3339),
                Some(remaining),
            )
            .map_err(api_err)?;
        if let Err(e) = self.core.connected(&self.c.connection.id) {
            self.core.ledger.remove(&record.id);
            return Err(api_err(e));
        }
        release.arm(&record.id);
        self.instance_id = Some(record.id.clone());
        self.token = Some(token.clone());
        self.entry.update_cloud(|c| c.instance_id = Some(record.id.clone()));
        let spec = LaunchSpec {
            name: record.name.clone(),
            offer_id: offer.id.clone(),
            disk_gb,
            token,
            lifetime_s: remaining.as_secs().max(1),
            worker_base_url: folo_cloud::worker_base_url(&values, env!("CARGO_PKG_VERSION")),
        };
        let provider_ref = match self.c.provider.launch(&values, &spec) {
            Ok(r) => r,
            Err(e) if e.kind == ErrorKind::Unavailable => match self.c.provider.find(&values, &spec.name) {
                Ok(refs) if !refs.is_empty() => {
                    self.warn(format!("the launch request failed ({e}), but the instance exists; using it"));
                    for extra in &refs[1..] {
                        if let Err(e) = self.c.provider.terminate(&values, extra) {
                            self.warn(format!("terminating the extra instance {extra}: {e}"));
                        }
                    }
                    refs[0].clone()
                }
                Ok(_) | Err(_) => return Err(failed(e.code(), e.message)),
            },
            Err(e) => {
                self.core.ledger.remove(&record.id);
                release.disarm();
                self.instance_id = None;
                self.entry.update_cloud(|c| c.instance_id = None);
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
            return Err(failed(
                "cloud_instance_lost",
                "the instance was terminated by hand before the world run started",
            ));
        }
        self.interrupted()?;
        Ok(Endpoint::Instance(provider_ref))
    }

    fn boot(&mut self, endpoint: Endpoint) -> std::result::Result<Client, WorldHalt> {
        let provisioned = matches!(endpoint, Endpoint::Instance(_));
        let timeout =
            if provisioned { self.core.tuning.boot_timeout } else { self.core.tuning.remote_boot_timeout };
        let boot_failed = |m: String| failed("cloud_boot_failed", m);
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
                let (url, tls_ca_pem) = loop {
                    self.interrupted()?;
                    match self.c.provider.state(&values, &r) {
                        Ok(state) if gone.believed(&state, believe_after) => {
                            self.interrupted()?;
                            return Err(boot_failed("the instance stopped before it started".into()));
                        }
                        Ok(InstanceState::Running { url, tls_ca_pem }) => break (url, tls_ca_pem),
                        _ => {}
                    }
                    if t0.elapsed() >= timeout {
                        return Err(boot_failed("the instance did not start before the boot timeout".into()));
                    }
                    self.wait(self.core.tuning.poll)?;
                };
                self.info(format!("the instance runs; waiting for its worker at {url}"));
                (url, tls_ca_pem, self.token.clone().unwrap_or_default(), Some(r))
            }
        };
        let client =
            worker::client(&url, &token, !provisioned, tls_ca_pem.as_deref()).map_err(boot_failed)?;
        let mut asked = Instant::now();
        let (health, system) = loop {
            self.interrupted()?;
            match client
                .get::<Health>("/health")
                .and_then(|h| Ok((h, client.get::<SystemResponse>("/system")?)))
            {
                Ok(x) => break x,
                Err(e) if e.status.map(|s| s.as_u16()) == Some(401) => {
                    return Err(boot_failed(format!("the worker at {url} rejected the token")));
                }
                Err(e) if t0.elapsed() >= timeout => {
                    return Err(boot_failed(format!("the worker at {url} did not answer in time ({e})")));
                }
                Err(_) => {}
            }
            if let Some(r) =
                instance.as_ref().filter(|_| asked.elapsed() >= self.core.tuning.poll * STATE_POLLS)
            {
                asked = Instant::now();
                if let Ok(state) = self.c.provider.state(&values, r)
                    && gone.believed(&state, believe_after)
                {
                    self.interrupted()?;
                    return Err(boot_failed("the instance stopped before its worker answered".into()));
                }
            }
            self.wait(self.core.tuning.poll)?;
        };
        worker::check(
            &system,
            &health.version,
            provisioned && self.core.tuning.require_gpu,
            self.entry.run().config.amp,
            false,
            false,
        )
        .map_err(boot_failed)?;
        if !system.features.iter().any(|f| f == FEATURE_WORLD_MODELS) {
            return Err(boot_failed(format!(
                "the worker runs FOLO {}, which does not advertise `{FEATURE_WORLD_MODELS}`",
                health.version
            )));
        }
        if let Some(id) = &self.instance_id {
            let _ = self.core.ledger.update(id, |i| {
                if i.status == CloudInstanceStatus::Starting {
                    i.status = CloudInstanceStatus::Running;
                }
            });
            let _ = self.core.ledger.booted(id);
        }
        let device = system.capabilities.map_or_else(|| "its default device".into(), |c| c.device);
        self.info(format!("the worker answers: FOLO {} training world models on {device}", health.version));
        Ok(client)
    }

    fn sync(&self, client: &Client) -> std::result::Result<String, WorldHalt> {
        let total = packed_world_len(&self.dataset)
            .map_err(|e| failed("data_error", format!("measuring world dataset: {e}")))?;
        let episodes = self.dataset.train.len() + self.dataset.val.len() + self.dataset.test.len();
        self.phase(
            CloudPhase::Syncing,
            format!("uploading world dataset {} ({episodes} episodes, {})", self.dataset_name, size(total)),
        );
        let fp = world_dataset_fingerprint(&self.dataset);
        let mut sent = 0u64;
        let mut shown = None::<Instant>;
        let mut progress = |p: TransferProgress| {
            sent = p.done_bytes;
            self.emit_progress(&mut shown, p, total);
        };
        let stop = || self.interrupted().is_err();
        let mut ctl = Control {
            progress: &mut progress,
            stop: &stop,
            backoff: transfer::FIRST_BACKOFF.min(self.core.tuning.poll),
        };
        let ds = client
            .upload_world_dataset(
                &self.dataset_name,
                fp,
                Some(total),
                |w| pack_world(&self.dataset, w).map(drop).map_err(|e| std::io::Error::other(e.to_string())),
                &mut ctl,
            )
            .map_err(|e| match e {
                TransferError::Stopped => self
                    .interrupted()
                    .err()
                    .unwrap_or_else(|| WorldHalt::Stopped("stopped during world dataset upload".into())),
                other => failed("cloud_sync_failed", format!("uploading world dataset: {other}")),
            })?;
        if sent == 0 {
            self.info("the worker already has this world dataset; nothing to send");
        }
        Ok(ds.id)
    }

    fn start_worker_run(
        &self,
        client: &Client,
        remote_dataset_id: String,
    ) -> std::result::Result<String, WorldHalt> {
        let run = self.entry.run();
        let name = worker_run_name(&run.name, &run.id);
        let mut cfg = run.config.clone();
        cfg.compute = None;
        cfg.device = "auto".into();
        cfg.dataset_id = remote_dataset_id;
        cfg.name = name.clone();

        self.interrupted()?;
        let earlier: Vec<String> = self
            .retry_worker("listing worker world runs", || client.list_world_runs(), || Ok(None))?
            .runs
            .into_iter()
            .filter(|r| r.name == name)
            .map(|r| r.id)
            .collect();

        let created = self.retry_worker(
            "starting the world run on the worker",
            || client.create_world_run(&cfg),
            || {
                let list = client.list_world_runs().map_err(|e| failed(e.code(), e.to_string()))?;
                Ok(list.runs.into_iter().find(|r| r.name == name && !earlier.contains(&r.id)))
            },
        )?;
        self.phase(CloudPhase::Training, format!("the worker took the world run as {}", created.id));
        self.entry.mark_running(Some(created.device.clone()), created.steps_per_epoch);
        Ok(created.id)
    }

    fn retry_worker<T>(
        &self,
        what: &str,
        mut call: impl FnMut() -> folo_client::Result<T>,
        mut recover: impl FnMut() -> std::result::Result<Option<T>, WorldHalt>,
    ) -> std::result::Result<T, WorldHalt> {
        let mut attempt = 1;
        loop {
            self.interrupted()?;
            match call() {
                Ok(v) => return Ok(v),
                Err(e) if e.is_transient() => {
                    if let Some(v) = recover()? {
                        return Ok(v);
                    }
                    if attempt >= ATTEMPTS {
                        return Err(failed("cloud_sync_failed", format!("{what}: {e}")));
                    }
                    attempt += 1;
                    self.wait(self.core.tuning.poll)?;
                }
                Err(e) => return Err(failed(e.code(), format!("{what}: {e}"))),
            }
        }
    }

    fn stop_remote_on_halt(&self, client: &Client, remote_id: &str) {
        if self.instance_id.is_none() {
            let quick = client.until(Instant::now() + Duration::from_secs(2));
            let _ = quick.stop_world_run(remote_id);
        }
    }

    fn mirror_until_done(
        &self,
        client: &Client,
        remote_id: &str,
    ) -> std::result::Result<MirrorEnd, WorldHalt> {
        let t = self.core.tuning.clone();
        let sse_window = (t.poll * 20).clamp(Duration::from_millis(250), Duration::from_secs(3));
        let (mut stop_requested_at, mut stop_acked, mut time_up) = (None, false, false);
        let (mut wait, mut unreachable, mut gone) = (t.poll, None::<Instant>, None::<Instant>);
        let mut cost_at = Instant::now();

        loop {
            if self.core.halt.is_on() {
                if !stop_acked {
                    self.stop_remote_on_halt(client, remote_id);
                }
                return Err(WorldHalt::Stopped("stopped because the server is shutting down".into()));
            }
            if self.instance_ended() {
                return Err(failed(
                    "cloud_instance_lost",
                    "the instance was terminated by hand before the world run ended",
                ));
            }
            let stopping = self.is_stopping();
            if stop_requested_at.is_none() && (stopping || self.past_deadline()) {
                time_up = !stopping;
                if time_up {
                    self.warn(format!(
                        "the time limit of {} is up; stopping the worker's world run",
                        self.hours()
                    ));
                }
                stop_requested_at = Some(Instant::now());
            }
            if let Some(req_at) = stop_requested_at {
                if Instant::now() >= req_at + t.lost_grace {
                    self.warn("the worker's world run did not stop in time; collecting what it has");
                    return Ok(MirrorEnd {
                        remote: client.get_world_run(remote_id).ok(),
                        terminal_status: None,
                        time_up,
                    });
                }
                if !stop_acked {
                    match client.stop_world_run(remote_id) {
                        Ok(_) => stop_acked = true,
                        Err(e) if e.code() == "world_run_not_active" => stop_acked = true,
                        Err(e) => self.warn(format!("asking the worker to stop the world run: {e}")),
                    }
                }
            }

            let window = match stop_requested_at {
                Some(req_at) => sse_window
                    .min((req_at + t.lost_grace).saturating_duration_since(Instant::now()))
                    .max(Duration::from_millis(1)),
                None => sse_window,
            };

            let mut terminal_status: Option<StatusEvent> = None;
            let sse_res = client.stream_world_events(remote_id, Some(window), |ev| {
                match ev {
                    WorldEvent::Step(s) => self.entry.record_step(s),
                    WorldEvent::Epoch(e) => self.entry.record_epoch(e),
                    WorldEvent::Sample(sample) => {
                        if is_valid_sample_id(&sample.sample_id) {
                            if let Ok(png) = client.world_run_sample_png(remote_id, &sample.sample_id) {
                                let _ = self.entry.record_sample(sample, &png);
                            }
                        } else {
                            tracing::warn!(
                                run = %self.entry.id(),
                                sample_id = %sample.sample_id,
                                "ignoring remote world sample with invalid sample_id"
                            );
                        }
                    }
                    WorldEvent::Log(line) => self.entry.record_log(line),
                    WorldEvent::Status(st) => {
                        if st.steps_per_epoch > 0 {
                            self.entry.mark_running(None, st.steps_per_epoch);
                        }
                        if !st.status.is_active() {
                            terminal_status = Some(st);
                            return ControlFlow::Break(());
                        }
                    }
                    WorldEvent::Cloud(_) => {}
                }
                if self.core.halt.is_on()
                    || self.instance_ended()
                    || (stop_requested_at.is_none() && (self.is_stopping() || self.past_deadline()))
                {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            });

            if self.core.halt.is_on() && terminal_status.is_none() {
                if !stop_acked {
                    self.stop_remote_on_halt(client, remote_id);
                }
                return Err(WorldHalt::Stopped("stopped because the server is shutting down".into()));
            }

            let mut need_poll_wait = false;
            let worker_err = match sse_res {
                Ok(end @ (SseEnd::Stopped | SseEnd::Eof | SseEnd::TimedOut)) => {
                    match client.get_world_run(remote_id) {
                        Ok(remote) => {
                            self.clear_unanswered();
                            (wait, unreachable, gone) = (t.poll, None, None);
                            self.entry.mark_running(Some(remote.device.clone()), remote.steps_per_epoch);
                            let _ = self.sync_metrics(client, remote_id);
                            self.sync_latest_samples(client, remote_id);
                            if terminal_status.is_some() || !remote.status.is_active() {
                                return Ok(MirrorEnd { remote: Some(remote), terminal_status, time_up });
                            }
                            if matches!(end, SseEnd::Eof) {
                                need_poll_wait = true;
                            }
                            None
                        }
                        Err(_) if terminal_status.is_some() => {
                            return Ok(MirrorEnd { remote: None, terminal_status, time_up });
                        }
                        Err(e) => Some(e),
                    }
                }
                Err(sse_err) if sse_err.code() == "world_run_not_found" => Some(sse_err),
                // Proxies such as Cloudflare Quick Tunnels do not support SSE: fall back to REST polling before
                // treating the worker as unreachable so training progress and completion still mirror cleanly.
                Err(sse_err) => match client.get_world_run(remote_id) {
                    Ok(remote) => {
                        self.clear_unanswered();
                        (wait, unreachable, gone) = (t.poll, None, None);
                        self.entry.mark_running(Some(remote.device.clone()), remote.steps_per_epoch);
                        let _ = self.sync_metrics(client, remote_id);
                        self.sync_latest_samples(client, remote_id);
                        if !remote.status.is_active() {
                            return Ok(MirrorEnd { remote: Some(remote), terminal_status, time_up });
                        }
                        need_poll_wait = true;
                        None
                    }
                    Err(_) => Some(sse_err),
                },
            };

            if need_poll_wait && let Err(halt) = self.wait(t.poll) {
                if self.core.halt.is_on() && !stop_acked {
                    self.stop_remote_on_halt(client, remote_id);
                }
                return Err(halt);
            }

            if let Some(e) = worker_err {
                if e.code() == "world_run_not_found" {
                    return Err(failed(
                        "cloud_instance_lost",
                        "the worker no longer has the world run (its server restarted or was replaced)",
                    ));
                }
                if unreachable.is_none() {
                    let now_ts = rfc3339(unix_now());
                    self.entry.update_cloud(|c| {
                        c.unanswered_since.get_or_insert(now_ts);
                    });
                    self.warn(format!(
                        "the worker did not answer ({e}); the world run goes on there, retrying"
                    ));
                }
                let since = *unreachable.get_or_insert_with(Instant::now);
                wait = (wait * 2).min(t.poll_max);
                let lost = match self.instance_state() {
                    Some(state) => {
                        if state.is_lost() {
                            gone.get_or_insert_with(Instant::now);
                        } else {
                            gone = None;
                        }
                        gone.is_some_and(|g| g.elapsed() >= t.lost_grace)
                    }
                    None => self.instance_id.is_none() && since.elapsed() >= t.lost_grace,
                };
                if lost {
                    return Err(failed(
                        "cloud_instance_lost",
                        format!("the worker stopped answering ({e}) and its instance is gone"),
                    ));
                }
                if let Err(halt) = self.wait(wait) {
                    if self.core.halt.is_on() && !stop_acked {
                        self.stop_remote_on_halt(client, remote_id);
                    }
                    return Err(halt);
                }
            }

            if cost_at.elapsed() >= COST_EVERY {
                if let Some(cost) = sum_instance_costs(&self.core, &[], self.instance_id.as_deref()) {
                    self.entry.update_cloud(|c| c.cost_usd = Some(cost));
                }
                cost_at = Instant::now();
            }
        }
    }

    fn clear_unanswered(&self) {
        if self.entry.run().cloud.is_some_and(|c| c.unanswered_since.is_some()) {
            self.entry.update_cloud(|c| c.unanswered_since = None);
        }
    }

    fn sync_metrics(&self, client: &Client, remote_id: &str) -> folo_client::Result<()> {
        let m: WorldRunMetrics = client.world_run_metrics(remote_id)?;
        for s in m.steps {
            self.entry.record_step(s);
        }
        for e in m.epochs {
            self.entry.record_epoch(e);
        }
        Ok(())
    }

    fn sync_latest_samples(&self, client: &Client, remote_id: &str) {
        if let Ok(samples) = client.world_run_samples(remote_id, None) {
            for sample in samples.samples {
                if !is_valid_sample_id(&sample.sample_id) {
                    tracing::warn!(
                        run = %self.entry.id(),
                        sample_id = %sample.sample_id,
                        "ignoring remote world sample with invalid sample_id"
                    );
                    continue;
                }
                if self.entry.has_sample(sample.epoch, &sample.sample_id) {
                    continue;
                }
                if let Ok(png) = client.world_run_sample_png(remote_id, &sample.sample_id) {
                    let _ = self.entry.record_sample(sample, &png);
                }
            }
        }
    }

    fn collect(
        &self,
        client: &Client,
        remote_id: &str,
        end: MirrorEnd,
    ) -> std::result::Result<Outcome, WorldHalt> {
        let _ = self.sync_metrics(client, remote_id);
        self.sync_latest_samples(client, remote_id);
        self.phase(CloudPhase::Collecting, "the world run ended on the worker; copying its weights");
        let weights_dir = self.dir.join("weights");
        std::fs::create_dir_all(&weights_dir)
            .map_err(|e| failed("cloud_sync_failed", format!("creating {}: {e}", weights_dir.display())))?;

        let mut copied_any = false;
        if end.remote.is_some() || end.terminal_status.is_some() {
            for last in [true, false] {
                let file = if last { "last.folo" } else { "best.folo" };
                let remote_mid = world_run_model_id(remote_id, last);
                let staged = weights_dir.join(format!(".{file}.final.download"));
                let dest = weights_dir.join(file);
                let mut shown = None::<Instant>;
                let mut progress = |p: TransferProgress| self.emit_progress(&mut shown, p, p.total_bytes);
                let stop = || self.core.halt.is_on();
                let mut ctl =
                    Control { progress: &mut progress, stop: &stop, backoff: transfer::FIRST_BACKOFF };
                match client.download_world_model_weights(&remote_mid, &staged, &mut ctl) {
                    Ok(_) => {
                        let placed = folo_nn::io::rename_over_observed(
                            &staged,
                            &dest,
                            folo_nn::io::RenameRetry::DEFAULT,
                            &mut || {},
                        );
                        if let Err(e) = placed {
                            let _ = std::fs::remove_file(&staged);
                            return Err(failed("cloud_sync_failed", format!("placing weights/{file}: {e}")));
                        }
                        copied_any = true;
                        self.info(format!("copied weights/{file}"));
                    }
                    Err(TransferError::Failed(e)) if e.code() == "world_model_not_found" => {
                        let _ = std::fs::remove_file(&staged);
                    }
                    Err(TransferError::Stopped) => {
                        let _ = std::fs::remove_file(&staged);
                        return Err(WorldHalt::Stopped("stopped while copying weights".into()));
                    }
                    Err(e) => {
                        let _ = std::fs::remove_file(&staged);
                        return Err(failed("cloud_sync_failed", format!("copying weights/{file}: {e}")));
                    }
                }
            }
        }
        if copied_any {
            self.entry.update_cloud(|c| c.synced = Some(rfc3339(unix_now())));
        }
        let outcome = match (end.remote, end.terminal_status) {
            (Some(r), _) if !r.status.is_active() => {
                Outcome { status: r.status, error: r.error, error_code: r.error_code }
            }
            (_, Some(st)) if !st.status.is_active() => {
                Outcome { status: st.status, error: st.error, error_code: st.error_code }
            }
            (Some(r), _) => Outcome::failed(
                "cloud_instance_lost",
                format!("the worker's world run did not stop in time (still {:?})", r.status),
            ),
            (None, _) => Outcome::failed(
                "cloud_instance_lost",
                "the worker's world run did not reach a terminal state in time",
            ),
        };
        if end.time_up && outcome.status == RunStatus::Stopped {
            self.info(format!("the time limit of {} ended the world run", self.hours()));
        }
        Ok(outcome)
    }
}

fn world_dataset_fingerprint(ds: &LoadedWorldDataset) -> Option<String> {
    let mut entries: Vec<(String, u64, u128)> = Vec::new();
    for entry in walkdir::WalkDir::new(&ds.root).into_iter().flatten() {
        if !entry.file_type().is_file() {
            continue;
        }
        let rel = entry.path().strip_prefix(&ds.root).ok()?.to_string_lossy().replace('\\', "/");
        let md = entry.metadata().ok()?;
        let mtime = md
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos());
        entries.push((rel, md.len(), mtime));
    }
    if entries.is_empty() {
        return None;
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut total = 0u64;
    for (rel, len, mtime) in &entries {
        total = total.saturating_add(*len);
        hash ^= fnv1a(rel.as_bytes());
        hash = hash.wrapping_mul(0x0100_0000_01b3) ^ *len;
        hash = hash.wrapping_mul(0x0100_0000_01b3) ^ (*mtime as u64);
    }
    Some(format!("world-ds-{}-{total:x}-{hash:016x}", entries.len()))
}
