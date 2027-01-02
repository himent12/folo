//! Cloud run executor thread: drives a cloud run through its phases with a panic-safe [`Release`] guard and
//! automatic spot-preemption checkpoint recovery.
//!
//! Modules: `launch`, `sync`, `swarm`, `train`, `mirror`.

mod launch;
mod mirror;
mod swarm;
mod sync;
mod train;

pub(crate) use mirror::publish as publish_staged;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use folo_api::{CloudOffer, CloudPhase, LogLevel, RunStatus, TransferProgress};
use folo_client::transfer::{self, TransferError};
use folo_cloud::InstanceState;

use super::background::Background;
use super::files::{self, RunLock};
use super::state::{Outcome, Private};
use super::{Connected, Core};
use crate::error::Result;
use crate::runs::{Ended, RunEntry};
use crate::util::{fnv1a, rfc3339, unix_now};

const LOG_PAGE: usize = 5000;
const PROGRESS_EVERY: Duration = Duration::from_secs(1);
const COST_EVERY: Duration = Duration::from_secs(60);
const TRANSFER_LOG_EVERY: Duration = Duration::from_secs(60);
/// Maximum attempts for one transient worker operation.
pub(super) const ATTEMPTS: u32 = 5;
const GONE_POLLS: u32 = 10;
const STATE_POLLS: u32 = 5;
const COPY_RETRY_EVERY: Duration = Duration::from_secs(60);
/// Early retries for a checkpoint that keeps arriving damaged.
const DAMAGED_COPY_RETRIES: u32 = 3;
const SLOW_STEP: Duration = Duration::from_secs(5);

pub(crate) struct Job {
    pub entry: Arc<RunEntry>,
    pub connected: Connected,
    pub upload: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Start,
    Recover,
}

pub(crate) fn spawn(core: Arc<Core>, job: Job, lock: RunLock, mode: Mode) -> std::io::Result<Background> {
    Background::spawn(format!("folo-cloud-{}", job.entry.id()), move || {
        let entry = job.entry.clone();
        entry.execute(|| {
            let watched = entry.clone();
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                Exec::new(core, job, lock).drive(mode)
            }))
            .unwrap_or_else(|_| {
                let msg = "the cloud run panicked (a bug); its instance was released";
                watched.log(LogLevel::Error, msg);
                watched.set_outcome(RunStatus::Failed, Some(msg.into()), Some("internal".into()));
                Ended::Finished
            })
        })
    })
}

pub(crate) fn abandon(core: &Core, entry: &Arc<RunEntry>, why: &str) -> Result<()> {
    let dir = core.run_dir(entry.id());
    let lock = files::try_lock_run_io(&dir, entry.id())?;
    if !entry.follow() {
        return Ok(());
    }
    entry.execute(|| {
        let _lock = lock;
        crate::runs::ensure_trailing_newline(&entry.metrics_path());
        crate::runs::ensure_trailing_newline(&dir.join("log.jsonl"));
        entry.log(LogLevel::Warn, format!("this server cannot follow or release the cloud run: {why}; if its instance still runs, terminate it in the provider's console"));
        entry.update_cloud(|c| c.unanswered_since = None);
        entry.set_outcome(RunStatus::Stopped, None, None);
        Ended::Finished
    });
    Ok(())
}

#[derive(Clone)]
enum Halt {
    Stopped(String),
    Failed(Outcome),
    Interrupted(CloudPhase),
    Preempted(String),
    LetGo,
}

crate::util::delegate_methods! {
    fn failed(code: &str, message: impl Into<String>) -> Halt => Halt::Failed(Outcome::failed(code, message));
    /// Allow intermediate events one second after the last publication, and always report completion.
    pub(super) fn should_emit_progress(shown: Option<Instant>, done: u64, total: u64) -> bool => shown.is_none_or(|t| t.elapsed() >= PROGRESS_EVERY) || done >= total;
    pub(crate) fn run_limit(core: &Core, max_hours: f32) -> Duration => core.tuning.max_run.unwrap_or(Duration::from_secs_f64(max_hours as f64 * 3600.0));
    pub(crate) fn format_hours(core: &Core, max_hours: f32) -> String => match core.tuning.max_run { Some(d) => format!("{:.1} s", d.as_secs_f64()), None => format!("{max_hours} h") };
    pub(crate) fn lookup_instance_state(core: &Core, c: &Connected, id: Option<&str>) -> Option<InstanceState> => c.provider.state(&c.connection.values(), &core.ledger.get(id?).ok()?.provider_ref?).ok();
    pub(crate) fn disk_for(bytes: u64) -> u32 => ((2.0 * bytes as f64 / 1e9).ceil() as u32).saturating_add(20).clamp(*super::DISK_GB.start(), *super::DISK_GB.end());
    pub(crate) fn ended_in(recorded: Option<CloudPhase>, phase: CloudPhase) -> Option<CloudPhase> => recorded.or_else(|| (!matches!(phase, CloudPhase::Releasing | CloudPhase::Released)).then_some(phase));
    fn preemption_backoff_for(base: Duration, attempt: u32) -> Duration => base.saturating_mul(1u32 << attempt.saturating_sub(1).min(2));
}

/// Use a fixed worker endpoint or resolve one from a provisioned instance.
pub(crate) enum Endpoint {
    Fixed(folo_cloud::Endpoint),
    Instance(String),
}

struct Synced {
    dataset_id: String,
    hybrid_digest: Option<[u8; 32]>,
    model: Option<(String, bool)>,
}

pub(crate) use launch::{boot_worker, mark_instance_running, provision_instance};
pub(crate) use sync::worker_run_name;

/// Shared worker lifecycle and interruption hooks for cloud executors.
pub(crate) trait CloudHost {
    type Halt;
    fn core(&self) -> &Core;
    fn connected(&self) -> &Connected;
    fn run_id(&self) -> &str;
    fn offer(&self) -> CloudOffer;
    fn token(&self) -> Option<&str>;
    fn info(&self, msg: impl Into<String>);
    fn warn(&self, msg: impl Into<String>);
    fn phase(&self, phase: CloudPhase, msg: impl Into<String>);
    fn arm_deadline(&mut self);
    fn ensure_deadline(&mut self) -> std::result::Result<(Option<f64>, Duration), Self::Halt>;
    fn interrupted(&self) -> std::result::Result<(), Self::Halt>;
    fn wait(&self, d: Duration) -> std::result::Result<(), Self::Halt>;
    fn fail(&self, code: &str, msg: String) -> Self::Halt;
}

/// Retries a transient worker HTTP call up to [`ATTEMPTS`] times, allowing `recover` to find an
/// already-applied mutation and `on_exhausted` to classify the final transient failure.
pub(crate) fn retry_worker<H: CloudHost, T>(
    host: &H,
    what: &str,
    check_before_call: bool,
    check_before_wait: bool,
    mut call: impl FnMut() -> folo_client::Result<T>,
    mut recover: impl FnMut() -> std::result::Result<Option<T>, H::Halt>,
    on_exhausted: impl FnOnce(String) -> H::Halt,
) -> std::result::Result<T, H::Halt> {
    let mut attempt = 1;
    loop {
        if check_before_call {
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
                if check_before_wait {
                    host.interrupted()?;
                }
                attempt += 1;
                host.wait(host.core().tuning.poll)?;
            }
            Err(e) => return Err(host.fail(e.code(), format!("{what}: {e}"))),
        }
    }
}

/// Records an unreachable worker poll, backs off `wait`, and returns `true` once the worker/instance is lost.
#[allow(clippy::too_many_arguments)]
pub(crate) fn track_worker_unreachable(
    core: &Core,
    c: &Connected,
    instance_id: Option<&str>,
    unreachable: &mut Option<Instant>,
    gone: &mut Option<Instant>,
    wait: &mut Duration,
    on_first_unreachable: impl FnOnce(String),
) -> bool {
    let t = &core.tuning;
    if unreachable.is_none() {
        on_first_unreachable(rfc3339(unix_now()));
    }
    let since = *unreachable.get_or_insert_with(Instant::now);
    *wait = (*wait * 2).min(t.poll_max);
    match lookup_instance_state(core, c, instance_id) {
        Some(state) => {
            if state.is_lost() {
                gone.get_or_insert_with(Instant::now);
            } else {
                *gone = None;
            }
            gone.is_some_and(|g| g.elapsed() >= t.lost_grace)
        }
        None => instance_id.is_none() && since.elapsed() >= t.lost_grace,
    }
}

pub(crate) fn is_instance_ended(core: &Core, id: Option<&str>) -> bool {
    let Some(id) = id else { return false };
    core.ledger.get(id).is_ok_and(|i| {
        matches!(
            i.status,
            folo_api::CloudInstanceStatus::Terminating
                | folo_api::CloudInstanceStatus::Terminated
                | folo_api::CloudInstanceStatus::Lost
        )
    })
}

pub(crate) fn terminate_and_log(
    core: &Core,
    id: &str,
    start_msg: &str,
    ok_verb: &str,
    noun: &str,
    log: impl Fn(LogLevel, String),
) -> bool {
    log(LogLevel::Info, start_msg.to_string());
    let wait = if core.halt.is_on() { Duration::ZERO } else { core.tuning.release_wait };
    match core.terminate_within(id, wait) {
        Ok(i) if !i.status.is_alive() => {
            let cost = i.cost_usd.map_or(String::new(), |c| format!("; it cost about ${c:.2}"));
            log(LogLevel::Info, format!("{ok_verb} {noun}{cost}"));
            true
        }
        Ok(i) => {
            let why = i.error.as_deref().unwrap_or("the provider has not confirmed it");
            log(
                LogLevel::Warn,
                format!(
                    "{noun} is not terminated yet ({why}); FOLO keeps trying in the background, see GET /api/cloud/instances or `folo cloud instances`"
                ),
            );
            true
        }
        Err(e) => {
            log(
                LogLevel::Warn,
                format!("terminating {noun}: {}; check GET /api/cloud/instances", e.body.message),
            );
            false
        }
    }
}

pub(crate) fn size(bytes: u64) -> String {
    let b = bytes as f64;
    match bytes {
        0..1_000_000 => format!("{:.1} kB", b / 1e3),
        1_000_000..1_000_000_000 => format!("{:.1} MB", b / 1e6),
        _ => format!("{:.1} GB", b / 1e9),
    }
}

fn file_fingerprint(path: &Path) -> Option<String> {
    let meta = std::fs::metadata(path).ok()?;
    let nanos = meta.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_nanos();
    Some(format!("file-{:x}-{nanos:x}-{:016x}", meta.len(), fnv1a(path.to_string_lossy().as_bytes())))
}

pub(crate) fn sum_instance_costs(core: &Core, prior_ids: &[String], current_id: Option<&str>) -> Option<f64> {
    let (mut total, mut any) = (0.0f64, false);
    for id in prior_ids.iter().map(String::as_str).chain(current_id) {
        if let Some(c) = core.ledger.get(id).ok().and_then(|i| i.cost_usd) {
            total += c;
            any = true;
        }
    }
    any.then(|| (total * 1e4).round() / 1e4)
}

struct Release {
    core: Arc<Core>,
    entry: Arc<RunEntry>,
    instance: Option<String>,
    prior_instances: Vec<String>,
    done: bool,
}

impl Release {
    fn new(
        core: Arc<Core>,
        entry: Arc<RunEntry>,
        instance: Option<String>,
        prior_instances: Vec<String>,
    ) -> Self {
        Self { core, entry, instance, prior_instances, done: false }
    }
    crate::util::delegate_methods! {
        fn arm(&mut self, id: &str) => { self.instance = Some(id.to_string()); };
        fn disarm(&mut self) => { self.instance = None; };
        fn keep(mut self) => { self.done = true; };
        fn finish(mut self) => self.release();
        fn terminate_instance(&self, id: &str, start_msg: &str, ok_verb: &str, noun: &str) -> bool => terminate_and_log(&self.core, id, start_msg, ok_verb, noun, |lvl, msg| self.entry.log(lvl, msg));
    }

    fn release_for_retry(&mut self) -> Option<String> {
        self.release_together(|| {
            if let Some(id) = &self.instance {
                self.terminate_instance(
                    id,
                    "releasing the preempted instance before resuming on a new worker",
                    "released",
                    "the preempted instance",
                );
            }
        });
        let id = self.instance.take()?;
        if !self.prior_instances.contains(&id) {
            self.prior_instances.push(id.clone());
        }
        self.sync_cost(None, false);
        Some(id)
    }

    fn release(&mut self) {
        if std::mem::replace(&mut self.done, true) {
            return;
        }
        self.entry.update_cloud(|c| {
            c.ended_in = ended_in(c.ended_in, c.phase);
            (c.unanswered_since, c.phase, c.progress) = (None, CloudPhase::Releasing, None);
        });
        self.release_together(|| match self.instance.as_deref() {
            Some(id)
                if self.terminate_instance(id, "terminating the instance", "terminated", "the instance") =>
            {
                self.sync_cost(Some(id), true);
            }
            Some(_) => {}
            None => self.sync_cost(None, false),
        });
        self.instance = None;
        self.entry.update_cloud(|c| c.phase = CloudPhase::Released);
    }

    fn sync_cost(&self, current: Option<&str>, allow_clear: bool) {
        let total = sum_instance_costs(&self.core, &self.prior_instances, current);
        if allow_clear || total.is_some() {
            self.entry.update_cloud(|c| c.cost_usd = total);
        }
    }
}

impl Drop for Release {
    fn drop(&mut self) {
        self.release();
    }
}

#[derive(Default)]
pub(crate) struct GoneSince(Option<Instant>);

impl GoneSince {
    pub(crate) fn believed(&mut self, state: &InstanceState, after: Duration) -> bool {
        match state {
            InstanceState::Stopped | InstanceState::Gone => {
                self.0.get_or_insert_with(Instant::now).elapsed() >= after
            }
            _ => {
                self.0 = None;
                false
            }
        }
    }
}

fn staged_copy(weights: &Path) -> PathBuf {
    static N: AtomicU64 = AtomicU64::new(0);
    weights.join(format!(
        ".last.folo.copy.{}.{}.download",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ))
}

struct Copying {
    thread: Option<JoinHandle<std::result::Result<(), TransferError>>>,
    cancel: Arc<AtomicBool>,
    staged: PathBuf,
}

impl Drop for Copying {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::SeqCst);
        let _ = std::fs::remove_file(&self.staged);
    }
}

struct Exec {
    core: Arc<Core>,
    entry: Arc<RunEntry>,
    c: Connected,
    fingerprint: Option<String>,
    private: Private,
    dir: PathBuf,
    queued_at: Option<u32>,
    copy_failed: Option<Instant>,
    /// Checkpoint copies in a row that arrived damaged.
    damaged_copies: u32,
    copying: Option<Copying>,
    // One coordinator owns the run lock and publishes progress. Scoped helpers share the
    // first failure, so a refused allocation interrupts every other boot or upload.
    coordinator_lock: Option<RunLock>,
    launch_error: Option<Arc<std::sync::OnceLock<Halt>>>,
}

impl Exec {
    fn new(core: Arc<Core>, job: Job, lock: RunLock) -> Exec {
        let dir = job.entry.dir().to_path_buf();
        Exec {
            core,
            private: Private::load(&dir),
            entry: job.entry,
            c: job.connected,
            fingerprint: job.upload,
            dir,
            queued_at: None,
            copy_failed: None,
            damaged_copies: 0,
            copying: None,
            coordinator_lock: Some(lock),
            launch_error: None,
        }
    }

    crate::util::delegate_methods! {
        pub(super) fn info(&self, msg: impl Into<String>) => self.entry.log(LogLevel::Info, msg);
        pub(super) fn warn(&self, msg: impl Into<String>) => self.entry.log(LogLevel::Warn, msg);
    }

    pub(super) fn emit_progress(&self, shown: &mut Option<Instant>, p: TransferProgress, total: u64) {
        if self.coordinator_lock.is_some() && should_emit_progress(*shown, p.done_bytes, total) {
            self.entry.update_cloud(|c| c.progress = Some(p));
            *shown = Some(Instant::now());
        }
    }

    fn drive(mut self, mode: Mode) -> Ended {
        if mode == Mode::Start {
            self.private = Private::default();
            self.save();
        }
        transfer::remove_partial(&self.dir.join("weights"));
        let mut release = Release::new(
            self.core.clone(),
            self.entry.clone(),
            self.private.instance_id.clone(),
            self.private.prior_instance_ids.clone(),
        );
        let mut next_mode = mode;
        let result = loop {
            let res = match next_mode {
                Mode::Start => self.start(&mut release),
                Mode::Recover => self.recover(&mut release),
            };
            match res {
                Err(Halt::Preempted(why)) => match self.prepare_preemption_resume(&mut release, &why) {
                    Ok(()) => next_mode = Mode::Start,
                    Err(halt) => break Err(halt),
                },
                other => break other,
            }
        };
        self.private.recovering_preemption = false;
        let outcome = match result {
            Ok(o) => o,
            Err(Halt::LetGo) if !self.hybrid() && self.phase_now() >= CloudPhase::Training => {
                release.keep();
                self.save();
                self.info("this server shuts down; the run keeps training on its worker, and the next `folo serve` on this data dir follows it again");
                return Ended::LetGo;
            }
            Err(Halt::LetGo) => {
                self.warn(format!("this server shuts down while the run is {}; it is stopped and its instance released (resume it with POST /api/runs and resume_run_id)", self.phase_now().as_str()));
                Outcome::plain(RunStatus::Stopped)
            }
            Err(Halt::Interrupted(phase)) => {
                self.warn(format!("the server stopped while the run was {}; it is stopped now and its instance released (resume it with POST /api/runs and resume_run_id)", phase.as_str()));
                Outcome::plain(RunStatus::Stopped)
            }
            Err(Halt::Stopped(why)) => {
                self.info(why);
                Outcome::plain(RunStatus::Stopped)
            }
            Err(Halt::Failed(o)) => {
                self.entry.log(LogLevel::Error, o.error.clone().unwrap_or_default());
                o
            }
            Err(Halt::Preempted(why)) => {
                let o = Outcome::failed("cloud_instance_lost", why);
                self.entry.log(LogLevel::Error, o.error.clone().unwrap_or_default());
                o
            }
        };
        self.private.outcome = Some(outcome.clone());
        self.save();
        release.finish();
        self.entry.set_outcome(outcome.status, outcome.error, outcome.error_code);
        Ended::Finished
    }

    crate::util::delegate_methods! {
        fn save(&self) => if self.coordinator_lock.is_some() { self.private.save(&self.dir); };
        fn phase_now(&self) -> CloudPhase => self.entry.run().cloud.map_or(CloudPhase::Provisioning, |c| c.phase);
        fn cost(&self) -> Option<f64> => sum_instance_costs(&self.core, &self.private.prior_instance_ids, self.private.instance_id.as_deref());
        fn offer(&self) -> CloudOffer => self.entry.run().cloud.map(|c| c.offer).expect("a cloud run has its offer");
        fn limit(&self) -> Duration => run_limit(&self.core, self.entry.run().config.compute.map_or(folo_api::DEFAULT_MAX_HOURS, |c| c.max_hours));
        fn hours(&self) -> String => format_hours(&self.core, self.entry.run().config.compute.map_or(0.0, |c| c.max_hours));
        fn arm_deadline(&mut self) => { let dl = unix_now() + self.limit().as_secs_f64(); self.private.deadline = Some(dl); self.entry.update_cloud(|c| c.deadline = Some(rfc3339(dl))); };
        fn past_deadline(&self) -> bool => self.private.deadline.is_some_and(|d| unix_now() >= d);
        pub(super) fn is_stopping(&self) -> bool => self.entry.stop_requested() || self.entry.run().status == RunStatus::Stopping;
        fn wait(&self, d: Duration) -> std::result::Result<(), Halt> => if self.core.halt.pause(d) { Err(Halt::LetGo) } else { Ok(()) };
        pub(super) fn clear_unanswered(&self) => if self.entry.run().cloud.is_some_and(|c| c.unanswered_since.is_some()) { self.entry.update_cloud(|c| c.unanswered_since = None); };
    }

    fn phase(&self, phase: CloudPhase, message: impl Into<String>) {
        if self.coordinator_lock.is_none() {
            return;
        }
        let cost = self.cost();
        self.entry.update_cloud(|c| (c.phase, c.progress, c.cost_usd) = (phase, None, cost.or(c.cost_usd)));
        self.info(message);
    }

    pub(super) fn ensure_deadline(&mut self) -> std::result::Result<Duration, Halt> {
        if let Some(dl) = self.private.deadline {
            let rem = dl - unix_now();
            if rem <= 0.0 {
                return Err(Halt::Stopped(format!(
                    "the time limit of {} ended the run before a replacement worker could launch",
                    self.hours()
                )));
            }
            Ok(Duration::from_secs_f64(rem))
        } else {
            self.arm_deadline();
            Ok(self.limit())
        }
    }
    pub(super) fn preempt_or_lost(&self, allow_preempt: bool, preempt_msg: String, lost_msg: String) -> Halt {
        if self.instance_ended() {
            return self.lost_by_hand();
        }
        if allow_preempt && self.c.provider.info().provisions && !self.is_stopping() && !self.past_deadline()
        {
            Halt::Preempted(preempt_msg)
        } else {
            failed("cloud_instance_lost", lost_msg)
        }
    }
    pub(super) fn check_stop_or_deadline(
        &self,
        stop_msg: &str,
        deadline_suffix: &str,
    ) -> std::result::Result<(), Halt> {
        if self.is_stopping() {
            Err(Halt::Stopped(stop_msg.into()))
        } else if self.past_deadline() {
            Err(Halt::Stopped(format!("the time limit of {} ended the run {deadline_suffix}", self.hours())))
        } else {
            Ok(())
        }
    }
    pub(super) fn guard(&self, stop_msg: &str, deadline_suffix: &str) -> std::result::Result<(), Halt> {
        if let Some(halt) = self.launch_error.as_deref().and_then(std::sync::OnceLock::get) {
            return Err(halt.clone());
        }
        if self.core.halt.is_on() {
            return Err(Halt::LetGo);
        }
        if self.instance_ended() {
            return Err(self.lost_by_hand());
        }
        self.check_stop_or_deadline(stop_msg, deadline_suffix)
    }

    pub(super) fn interrupted(&self) -> std::result::Result<(), Halt> {
        let msg = if self.private.preemptions > 0 {
            "stopped during preemption recovery before the replacement worker trained; synced checkpoint weights/last.folo kept"
        } else {
            "stopped before the worker trained"
        };
        self.guard(msg, "before it trained")
    }

    fn prepare_preemption_resume(
        &mut self,
        release: &mut Release,
        why: &str,
    ) -> std::result::Result<(), Halt> {
        self.reap_copy();
        self.copying = None;
        self.guard(
            "stop requested during preemption recovery; synced checkpoint weights/last.folo kept",
            "after worker preemption",
        )?;
        let max_retries = self.entry.max_preempt_retries().unwrap_or(self.core.tuning.max_preemption_retries);
        if max_retries == 0 {
            return Err(failed(
                "cloud_instance_lost",
                format!("{why}; the weights copied so far stay (resume the run to continue from them)"),
            ));
        }
        if self.private.preemptions >= max_retries {
            return Err(failed(
                "cloud_instance_lost",
                format!(
                    "{why}; automatic checkpoint resume exhausted all {max_retries} attempt(s) — the weights copied so far stay (resume the run to continue from them)"
                ),
            ));
        }
        let (resume_epoch, ckpt_best) = self
            .entry
            .resumable_checkpoint()
            .map_err(|reason| failed("cloud_instance_lost", format!("{why}; {reason}")))?;
        if let Some(id) = self.private.instance_id.as_deref()
            && !self.core.ledger.begin_release(id).unwrap_or(false)
        {
            return Err(self.lost_by_hand());
        }
        if let Some(old_id) = release.release_for_retry()
            && !self.private.prior_instance_ids.contains(&old_id)
        {
            self.private.prior_instance_ids.push(old_id);
        }
        self.private.preemptions += 1;
        self.private.swarm_instances.clear();
        let attempt = self.private.preemptions;
        (
            self.private.instance_id,
            self.private.worker_url,
            self.private.tls_ca_pem,
            self.private.token,
            self.private.run_id,
        ) = (None, None, None, None, None);
        (
            self.private.recovering_preemption,
            self.private.after_step,
            self.private.after_epoch,
            self.private.after_log,
        ) = (true, 0, 0, 0);
        (self.queued_at, self.copy_failed, self.damaged_copies) = (None, None, 0);
        self.entry.rollback_to_checkpoint(resume_epoch, ckpt_best);
        self.save();

        let total_cost = self.cost();
        self.entry.update_cloud(|c| {
            (c.instance_id, c.unanswered_since, c.progress, c.phase) =
                (None, None, None, CloudPhase::Provisioning);
            c.cost_usd = total_cost.or(c.cost_usd);
        });
        let backoff = preemption_backoff_for(self.core.tuning.preemption_backoff, attempt);
        let delay = if backoff.is_zero() {
            String::new()
        } else {
            format!(" after {:.1}s backoff", backoff.as_secs_f64())
        };
        self.warn(format!("worker preempted or lost ({why}); auto-resuming from synced checkpoint weights/last.folo (epoch {resume_epoch}, attempt {attempt}/{max_retries}{delay})"));
        let t0 = Instant::now();
        loop {
            if self.core.halt.is_on() {
                return Err(Halt::LetGo);
            }
            self.check_stop_or_deadline(
                "stopped during preemption recovery; synced checkpoint weights/last.folo kept",
                "during preemption recovery",
            )?;
            let rem = backoff.saturating_sub(t0.elapsed());
            if rem.is_zero() {
                return Ok(());
            }
            self.wait(self.core.tuning.poll.min(rem))?;
        }
    }
}

impl CloudHost for Exec {
    type Halt = Halt;
    crate::util::delegate_methods! {
        fn info(&self, msg: impl Into<String>) => Exec::info(self, msg);
        fn warn(&self, msg: impl Into<String>) => Exec::warn(self, msg);
        fn phase(&self, phase: CloudPhase, msg: impl Into<String>) => Exec::phase(self, phase, msg);
        fn arm_deadline(&mut self) => Exec::arm_deadline(self);
        fn ensure_deadline(&mut self) -> std::result::Result<(Option<f64>, Duration), Halt> => { let rem = Exec::ensure_deadline(self)?; Ok((self.private.deadline, rem)) };
        fn core(&self) -> &Core => &self.core;
        fn connected(&self) -> &Connected => &self.c;
        fn run_id(&self) -> &str => self.entry.id();
        fn offer(&self) -> CloudOffer => Exec::offer(self);
        fn token(&self) -> Option<&str> => self.private.token.as_deref();
        fn interrupted(&self) -> std::result::Result<(), Halt> => Exec::interrupted(self);
        fn wait(&self, d: Duration) -> std::result::Result<(), Halt> => Exec::wait(self, d);
        fn fail(&self, code: &str, msg: String) -> Halt => failed(code, msg);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cloud::test_util::test_offer;

    #[test]
    fn a_release_records_the_phase_it_started_in_once() {
        for (rec, cur, want) in [
            (None, CloudPhase::Syncing, Some(CloudPhase::Syncing)),
            (Some(CloudPhase::Syncing), CloudPhase::Releasing, Some(CloudPhase::Syncing)),
            (None, CloudPhase::Releasing, None),
            (None, CloudPhase::Released, None),
        ] {
            assert_eq!(ended_in(rec, cur), want);
        }
    }

    #[test]
    fn sizes_and_disks() {
        assert_eq!((size(1_234).as_str(), size(4_800_000_000).as_str()), ("1.2 kB", "4.8 GB"));
        assert_eq!((disk_for(0), disk_for(4_800_000_000), disk_for(u64::MAX / 4)), (20, 30, 4096));
    }

    #[test]
    fn begin_release_detects_manual_termination_race() {
        let dir = folo_test_support::TestDir::new("cloud-begin-preemption-release");
        let cloud = dir.join("cloud");
        let l = crate::cloud::ledger::Ledger::new(&cloud, cloud.join(".lock"), vec![]);
        let a = l.create("cc_1", "p", "run_1", &test_offer(Some(1.0)), None, None).unwrap();
        l.update(&a.id, |i| i.status = folo_api::CloudInstanceStatus::Running).unwrap();
        assert!(l.begin_release(&a.id).unwrap());
        assert_eq!(l.get(&a.id).unwrap().status, folo_api::CloudInstanceStatus::Terminating);
        assert!(!l.begin_release(&a.id).unwrap());
    }

    #[test]
    fn gone_is_believed_only_while_it_is_the_only_answer() {
        let (after, run) = (Duration::from_millis(60), InstanceState::running("http://w"));
        let mut g = GoneSince::default();
        assert!(!g.believed(&InstanceState::Gone, after));
        std::thread::sleep(after);
        assert!(g.believed(&InstanceState::Stopped, after));
        assert!(
            !g.believed(&run, after)
                && !g.believed(&InstanceState::Gone, after)
                && !g.believed(&InstanceState::Starting, after)
        );
        std::thread::sleep(after);
        assert!(!g.believed(&InstanceState::Gone, after));
        std::thread::sleep(after);
        assert!(g.believed(&InstanceState::Gone, after));
    }

    #[test]
    fn a_copy_that_is_dropped_leaves_no_staged_file_and_tells_its_thread() {
        let dir = folo_test_support::TestDir::new("cloud-copying");
        let (staged, newer) = (staged_copy(&dir), staged_copy(&dir));
        assert_ne!(staged, newer);
        std::fs::write(&staged, b"old").unwrap();
        std::fs::write(&newer, b"new").unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        drop(Copying { thread: None, cancel: cancel.clone(), staged: staged.clone() });
        assert!(cancel.load(Ordering::SeqCst) && !staged.exists() && newer.exists());
        std::fs::write(&staged, b"x").unwrap();
        transfer::remove_partial(&dir);
        assert!(!staged.exists() && !newer.exists());
    }

    #[test]
    fn preemption_backoff_doubles_and_caps_at_4x() {
        let base = Duration::from_secs(10);
        for (a, s) in [(1, 10), (2, 20), (3, 40), (4, 40)] {
            assert_eq!(preemption_backoff_for(base, a), Duration::from_secs(s));
        }
        assert_eq!(preemption_backoff_for(Duration::ZERO, 2), Duration::ZERO);
    }
}
