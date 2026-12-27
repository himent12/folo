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
    CloudOffer, CloudPhase, FEATURE_WORLD_MODELS, LogLevel, RunStatus, StatusEvent, TransferProgress,
    WorldEvent, WorldRun, WorldRunMetrics, WorldSample,
};
use folo_client::Client;
use folo_client::sse::SseEnd;
use folo_client::transfer::{self, Control, TransferError};
use folo_data::world::{LoadedWorldDataset, WorldDataset as _, pack_world, packed_world_len};

use super::executor::{
    ATTEMPTS, CloudHost, Endpoint, boot_worker, disk_for, ended_in, format_hours, is_instance_ended,
    mark_instance_running, provision_instance, publish_staged, run_limit, should_emit_progress, size,
    sum_instance_costs, terminate_and_log, track_worker_unreachable, worker_run_name,
};
use super::files::RunLock;
use super::state::Outcome;
use super::{Connected, Core, worker};
use crate::util::{dir_content_digest, rfc3339, unix_now};
use crate::world::runs::{WorldRunEntry, is_valid_sample_id, world_run_model_id};

const COST_EVERY: Duration = Duration::from_secs(60);

pub(crate) struct WorldJob {
    pub entry: Arc<WorldRunEntry>,
    pub dataset: Arc<LoadedWorldDataset>,
    pub dataset_name: String,
    pub connected: Connected,
}

pub(crate) fn spawn(core: Arc<Core>, job: WorldJob, lock: RunLock) -> std::io::Result<JoinHandle<()>> {
    std::thread::Builder::new().name(format!("folo-cloud-world-{}", job.entry.id())).spawn(move || {
        let entry = job.entry.clone();
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            WorldExec::new(core, job, lock).drive();
        }))
        .is_err()
        {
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
        if let Some(id) = self.instance.take()
            && terminate_and_log(
                &self.core,
                &id,
                "terminating the instance",
                "terminated",
                "the instance",
                |l, m| self.entry.log(l, m),
            )
        {
            let total = sum_instance_costs(&self.core, &[], Some(&id));
            self.entry.update_cloud(|c| c.cost_usd = total);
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
        if should_emit_progress(*shown, p.done_bytes, total) {
            self.entry.update_cloud(|c| c.progress = Some(p));
            *shown = Some(Instant::now());
        }
    }

    fn offer(&self) -> CloudOffer {
        self.entry.run().cloud.map(|c| c.offer).expect("a cloud world run has its offer")
    }
    fn limit(&self) -> Duration {
        run_limit(
            &self.core,
            self.entry.run().config.compute.map_or(folo_api::DEFAULT_MAX_HOURS, |c| c.max_hours),
        )
    }
    fn hours(&self) -> String {
        format_hours(&self.core, self.entry.run().config.compute.map_or(0.0, |c| c.max_hours))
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
    fn instance_ended(&self) -> bool {
        is_instance_ended(&self.core, self.instance_id.as_deref())
    }
    fn phase(&self, phase: CloudPhase, message: impl Into<String>) {
        let cost = sum_instance_costs(&self.core, &[], self.instance_id.as_deref());
        self.entry.update_cloud(|c| (c.phase, c.progress, c.cost_usd) = (phase, None, cost.or(c.cost_usd)));
        self.info(message);
    }

    fn interrupted(&self) -> std::result::Result<(), WorldHalt> {
        if self.core.halt.is_on() {
            Err(WorldHalt::Stopped("stopped because the server is shutting down".into()))
        } else if self.instance_ended() {
            Err(failed(
                "cloud_instance_lost",
                "the instance was terminated by hand before the world run ended",
            ))
        } else if self.is_stopping() {
            Err(WorldHalt::Stopped("stopped before the worker trained".into()))
        } else if self.past_deadline() {
            Err(WorldHalt::Stopped(format!(
                "the time limit of {} ended the world run before it trained",
                self.hours()
            )))
        } else {
            Ok(())
        }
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
        let compute = self.entry.run().config.compute.expect("cloud world run has compute");
        provision_instance(
            self,
            |exec| {
                let len = packed_world_len(&exec.dataset)
                    .map_err(|e| failed("data_error", format!("measuring world dataset: {e}")))?;
                Ok(compute.disk_gb.unwrap_or_else(|| disk_for(len)))
            },
            false,
            |exec, armed| {
                if let Some((record_id, token)) = armed {
                    release.arm(record_id);
                    (exec.instance_id, exec.token) = (Some(record_id.to_string()), Some(token.to_string()));
                    exec.entry.update_cloud(|c| c.instance_id = Some(record_id.to_string()));
                } else {
                    release.disarm();
                    exec.instance_id = None;
                    exec.entry.update_cloud(|c| c.instance_id = None);
                }
            },
            |exec, values, spec| exec.c.provider.launch(values, spec),
            |_, _| {
                failed(
                    "cloud_instance_lost",
                    "the instance was terminated by hand before the world run started",
                )
            },
        )
    }

    fn boot(&mut self, endpoint: Endpoint) -> std::result::Result<Client, WorldHalt> {
        let timeout = if matches!(endpoint, Endpoint::Instance(_)) {
            self.core.tuning.boot_timeout
        } else {
            self.core.tuning.remote_boot_timeout
        };
        let boot_failed = |m: String| failed("cloud_boot_failed", m);
        let booted = boot_worker(
            self,
            endpoint,
            timeout,
            |url| format!("the instance runs; waiting for its worker at {url}"),
            || "the instance did not start before the boot timeout".into(),
            |url, e| format!("the worker at {url} did not answer in time ({e})"),
            |_, _| "the instance stopped before its worker answered".into(),
        )?;
        worker::check(
            &booted.system,
            &booted.health.version,
            booted.provisioned && self.core.tuning.require_gpu,
            self.entry.run().config.amp,
            false,
            false,
        )
        .map_err(boot_failed)?;
        if !booted.system.features.iter().any(|f| f == FEATURE_WORLD_MODELS) {
            return Err(boot_failed(format!(
                "the worker runs FOLO {}, which does not advertise `{FEATURE_WORLD_MODELS}`",
                booted.health.version
            )));
        }
        mark_instance_running(&self.core, self.instance_id.as_deref());
        let device = booted.system.capabilities.map_or_else(|| "its default device".into(), |c| c.device);
        self.info(format!(
            "the worker answers: FOLO {} training world models on {device}",
            booted.health.version
        ));
        Ok(booted.client)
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
        let (mut sent, mut shown) = (0u64, None::<Instant>);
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
        (cfg.compute, cfg.device, cfg.dataset_id, cfg.name) =
            (None, "auto".into(), remote_dataset_id, name.clone());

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
            let _ = client.until(Instant::now() + Duration::from_secs(2)).stop_world_run(remote_id);
        }
    }

    fn record_remote_sample(
        &self,
        client: &Client,
        remote_id: &str,
        sample: WorldSample,
        skip_existing: bool,
    ) {
        if !is_valid_sample_id(&sample.sample_id) {
            tracing::warn!(
                run = %self.entry.id(),
                sample_id = %sample.sample_id,
                "ignoring remote world sample with invalid sample_id"
            );
            return;
        }
        if skip_existing && self.entry.has_sample(sample.epoch, &sample.sample_id) {
            return;
        }
        if let Ok(png) = client.world_run_sample_png(remote_id, &sample.sample_id) {
            let _ = self.entry.record_sample(sample, &png);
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

            let window = stop_requested_at.map_or(sse_window, |req_at| {
                sse_window
                    .min((req_at + t.lost_grace).saturating_duration_since(Instant::now()))
                    .max(Duration::from_millis(1))
            });
            let mut terminal_status: Option<StatusEvent> = None;
            let sse_res = client.stream_world_events(remote_id, Some(window), |ev| {
                match ev {
                    WorldEvent::Step(s) => self.entry.record_step(s),
                    WorldEvent::Epoch(e) => self.entry.record_epoch(e),
                    WorldEvent::Sample(sample) => self.record_remote_sample(client, remote_id, sample, false),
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

            // Reconcile state via REST after SSE closes/times out, or when a proxy (e.g. Cloudflare Quick Tunnel)
            // rejects SSE outright — fall back to REST polling before treating the worker as unreachable.
            let mut need_poll_wait = false;
            let worker_err = if matches!(&sse_res, Err(e) if e.code() == "world_run_not_found") {
                sse_res.err()
            } else {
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
                        need_poll_wait = matches!(sse_res, Ok(SseEnd::Eof) | Err(_));
                        None
                    }
                    Err(_) if sse_res.is_ok() && terminal_status.is_some() => {
                        return Ok(MirrorEnd { remote: None, terminal_status, time_up });
                    }
                    Err(get_err) => Some(sse_res.err().unwrap_or(get_err)),
                }
            };

            let wait_halt = |dur: Duration| -> std::result::Result<(), WorldHalt> {
                self.wait(dur).inspect_err(|_| {
                    if self.core.halt.is_on() && !stop_acked {
                        self.stop_remote_on_halt(client, remote_id);
                    }
                })
            };
            if need_poll_wait {
                wait_halt(t.poll)?;
            }

            if let Some(e) = worker_err {
                if e.code() == "world_run_not_found" {
                    return Err(failed(
                        "cloud_instance_lost",
                        "the worker no longer has the world run (its server restarted or was replaced)",
                    ));
                }
                let lost = track_worker_unreachable(
                    &self.core,
                    &self.c,
                    self.instance_id.as_deref(),
                    &mut unreachable,
                    &mut gone,
                    &mut wait,
                    |now_ts| {
                        self.entry.update_cloud(|c| {
                            c.unanswered_since.get_or_insert(now_ts);
                        });
                        self.warn(format!(
                            "the worker did not answer ({e}); the world run goes on there, retrying"
                        ));
                    },
                );
                if lost {
                    return Err(failed(
                        "cloud_instance_lost",
                        format!("the worker stopped answering ({e}) and its instance is gone"),
                    ));
                }
                wait_halt(wait)?;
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
        m.steps.into_iter().for_each(|s| self.entry.record_step(s));
        m.epochs.into_iter().for_each(|e| self.entry.record_epoch(e));
        Ok(())
    }

    fn sync_latest_samples(&self, client: &Client, remote_id: &str) {
        if let Ok(samples) = client.world_run_samples(remote_id, None) {
            for sample in samples.samples {
                self.record_remote_sample(client, remote_id, sample, true);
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
                        publish_staged(&staged, &dest, &mut || {}).map_err(|e| {
                            failed("cloud_sync_failed", format!("placing weights/{file}: {e}"))
                        })?;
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

impl CloudHost for WorldExec {
    type Halt = WorldHalt;
    fn core(&self) -> &Core {
        &self.core
    }
    fn connected(&self) -> &Connected {
        &self.c
    }
    fn run_id(&self) -> &str {
        self.entry.id()
    }
    fn offer(&self) -> CloudOffer {
        WorldExec::offer(self)
    }
    fn token(&self) -> Option<&str> {
        self.token.as_deref()
    }
    fn info(&self, msg: impl Into<String>) {
        WorldExec::info(self, msg);
    }
    fn warn(&self, msg: impl Into<String>) {
        WorldExec::warn(self, msg);
    }
    fn phase(&self, phase: CloudPhase, msg: impl Into<String>) {
        WorldExec::phase(self, phase, msg);
    }
    fn arm_deadline(&mut self) {
        WorldExec::arm_deadline(self);
    }
    fn ensure_deadline(&mut self) -> std::result::Result<(Option<f64>, Duration), WorldHalt> {
        WorldExec::arm_deadline(self);
        Ok((self.deadline, self.limit()))
    }
    fn interrupted(&self) -> std::result::Result<(), WorldHalt> {
        WorldExec::interrupted(self)
    }
    fn wait(&self, d: Duration) -> std::result::Result<(), WorldHalt> {
        WorldExec::wait(self, d)
    }
    fn fail(&self, code: &str, msg: String) -> WorldHalt {
        failed(code, msg)
    }
}

fn world_dataset_fingerprint(ds: &LoadedWorldDataset) -> Option<String> {
    let (count, total, hash) = dir_content_digest(&ds.root)?;
    Some(format!("world-ds-{count}-{total:x}-{hash:016x}"))
}
