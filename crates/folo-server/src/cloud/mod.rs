//! Cloud control plane (docs/CLOUD.md): manages connections, instance ledger, reaper, and per-run executors.
//!
//! Modules: `connections`, `ledger`, `reaper`, `executor`, `worker`, `world`, `state`, `files`, `background`.

mod background;
mod connections;
mod executor;
mod files;
mod ledger;
mod reaper;
mod state;
mod worker;
mod world;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use axum::http::StatusCode;
use folo_api::{
    CloudConnection, CloudInstance, CloudOffer, CloudOfferList, CloudPhase, CloudProvider, Compute,
    ConnectCloud, MAX_MAX_HOURS, MIN_MAX_HOURS, RunCloud, RunStatus,
};
use folo_cloud::{Provider, Values};

use crate::error::{Error, Result};
use crate::util::{read_json, rfc3339, unix_now};
use background::Background;
use connections::{Connections, Stored};
use ledger::Ledger;

pub(crate) use connections::{not_found as connection_not_found, redact};
pub(crate) use executor::{Job, Mode};
pub use ledger::KEEP_ENDED;
pub(crate) use ledger::not_found as instance_not_found;
pub(crate) use world::WorldJob;

/// Offers cache TTL (`?refresh=true` bypasses).
pub const OFFERS_TTL: Duration = Duration::from_secs(60);
/// Valid `compute.disk_gb` range.
pub const DISK_GB: std::ops::RangeInclusive<u32> = 10..=4096;
/// Maximum wait during [`Cloud::shutdown`] for worker/reaper threads.
pub const SHUTDOWN_WAIT: Duration = Duration::from_secs(30);

/// Control-plane timings and preemption-recovery policy (docs/CLOUD.md).
#[derive(Clone, Debug)]
pub struct Tuning {
    pub poll: Duration,
    pub poll_max: Duration,
    pub boot_timeout: Duration,
    pub remote_boot_timeout: Duration,
    pub checkpoint_every: Duration,
    /// Interval between paid Colab balance and follower checks during training.
    pub swarm_check_every: Duration,
    /// Whole-transfer budget for each of the leader's two final checkpoint downloads.
    pub swarm_checkpoint_timeout: Duration,
    pub reaper_every: Duration,
    pub unseen_every: Duration,
    pub unseen_late_every: Duration,
    pub lost_grace: Duration,
    pub release_wait: Duration,
    pub require_gpu: bool,
    pub max_run: Option<Duration>,
    pub max_preemption_retries: u32,
    pub preemption_backoff: Duration,
}

impl Default for Tuning {
    fn default() -> Tuning {
        let s = Duration::from_secs;
        Tuning {
            poll: s(1),
            poll_max: s(30),
            boot_timeout: s(900),
            remote_boot_timeout: s(60),
            checkpoint_every: s(600),
            swarm_check_every: s(60),
            swarm_checkpoint_timeout: s(90),
            reaper_every: s(30),
            unseen_every: s(600),
            unseen_late_every: s(3600),
            lost_grace: s(600),
            release_wait: s(60),
            require_gpu: true,
            max_run: None,
            max_preemption_retries: 3,
            preemption_backoff: s(10),
        }
    }
}

pub(crate) fn provider_error(provisions: bool) -> impl Fn(folo_cloud::Error) -> Error {
    use folo_cloud::ErrorKind as K;
    move |e| {
        let code = e.code();
        let status = folo_api::codes::find(code)
            .and_then(|c| StatusCode::from_u16(c.status).ok())
            .unwrap_or(StatusCode::BAD_GATEWAY);
        let hint = match (e.kind, provisions) {
            (K::Auth, true) => Some("check the credentials in the provider's console, then connect again"),
            (K::Auth, false) => Some("check the server's `--token` (or FOLO_TOKEN), then connect again"),
            (K::Unavailable, true) => Some("the provider's API did not answer as expected; try again"),
            (K::Unavailable, false) => {
                Some("check that the server runs and that this machine can reach its address, then try again")
            }
            (K::NoOffer, _) => {
                Some("GET /api/cloud/connections/{id}/offers lists what the connection can run on now")
            }
            _ => None,
        };
        let mut err = Error::new(status, code, e.message);
        if let Some(h) = hint {
            err = err.hint(h);
        }
        err
    }
}

#[derive(Default)]
pub(crate) struct Halt {
    on: Mutex<bool>,
    wake: Condvar,
}

impl Halt {
    crate::util::delegate_methods! {
        pub fn is_on(&self) -> bool => *self.on.lock().unwrap();
        pub fn pause(&self, d: Duration) -> bool => *self.wake.wait_timeout_while(self.on.lock().unwrap(), d, |on| !*on).unwrap().0;
        fn set(&self) => { *self.on.lock().unwrap() = true; self.wake.notify_all(); };
    }
}

pub(crate) struct Core {
    data_dir: PathBuf,
    providers: Vec<Arc<dyn Provider>>,
    pub tuning: Tuning,
    connections: Connections,
    pub ledger: Ledger,
    offers: Mutex<HashMap<String, (Instant, CloudOfferList)>>,
    pub halt: Halt,
}

#[derive(Clone)]
pub(crate) struct Connected {
    pub connection: Stored,
    pub provider: Arc<dyn Provider>,
}

impl Core {
    crate::util::delegate_methods! {
        fn provider(&self, id: &str) -> Result<Arc<dyn Provider>> { self.providers.iter().find(|p| p.info().id == id).cloned().ok_or_else(|| Error::not_found("provider", id).hint("GET /api/cloud/providers (`folo cloud providers`) lists the providers this server knows")) }
        /// Resolves a stored connection together with its provider implementation.
        pub fn connected(&self, id: &str) -> Result<Connected> { let connection = self.connections.get(id)?; let provider = self.provider(&connection.provider)?; Ok(Connected { connection, provider }) }
        /// Returns the directory for either a detector run or a world run (`wrun_*`).
        pub fn run_dir(&self, id: &str) -> PathBuf { if id.starts_with("wrun_") { self.data_dir.join("world").join("runs").join(id) } else { self.data_dir.join("runs").join(id) } }
    }

    fn offers(&self, c: &Connected, refresh: bool) -> Result<CloudOfferList> {
        if !refresh
            && let Some((at, list)) = self.offers.lock().unwrap().get(&c.connection.id)
            && at.elapsed() < OFFERS_TTL
        {
            return Ok(list.clone());
        }
        let offers = c
            .provider
            .offers(&c.connection.values())
            .map_err(provider_error(c.provider.info().provisions))?;
        let list = CloudOfferList { offers, fetched: rfc3339(unix_now()) };
        self.offers.lock().unwrap().insert(c.connection.id.clone(), (Instant::now(), list.clone()));
        Ok(list)
    }

    fn in_use(&self, id: &str) -> Result<()> {
        let live = self
            .ledger
            .list_without_pruning()
            .into_iter()
            .filter(|i| i.connection_id == id && i.status.is_alive())
            .count();
        let mut runs = active_runs(&self.data_dir.join("runs"), id);
        runs.extend(active_runs(&self.data_dir.join("world").join("runs"), id));
        runs.sort();
        if live == 0 && runs.is_empty() {
            return Ok(());
        }
        let mut what = Vec::new();
        if live > 0 {
            what.push(format!("{live} live instance(s)"));
        }
        if !runs.is_empty() {
            what.push(format!("active run(s) {}", runs.join(", ")));
        }
        let msg = format!("connection '{id}' has {}", what.join(" and "));
        Err(Error::conflict("connection_in_use", msg)
            .hint("stop its runs and wait until GET /api/cloud/instances shows its instances terminated"))
    }
}

fn active_runs(runs_dir: &Path, id: &str) -> Vec<String> {
    let mut out: Vec<String> = std::fs::read_dir(runs_dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| read_json::<serde_json::Value>(&e.path().join("run.json")))
        .filter_map(|v| {
            let run = v.get("run")?;
            let status: RunStatus = serde_json::from_value(run.get("status")?.clone()).ok()?;
            let cid = run.pointer("/config/compute/connection_id")?.as_str()?;
            (status.is_active() && cid == id).then(|| run.get("id")?.as_str().map(str::to_string)).flatten()
        })
        .collect();
    out.sort();
    out
}

/// The cloud control plane for one data dir.
pub struct Cloud {
    core: Arc<Core>,
    threads: Mutex<Vec<Background>>,
}

impl Cloud {
    /// Opens the control plane with default providers and timings.
    pub fn open(data_dir: &Path) -> Cloud {
        Cloud::with(data_dir, folo_cloud::providers(), Tuning::default())
    }

    /// Opens the control plane with custom `providers` and `tuning`.
    pub fn with(data_dir: &Path, providers: Vec<Arc<dyn Provider>>, tuning: Tuning) -> Cloud {
        let dir = data_dir.join("cloud");
        let lock = dir.join(".lock");
        let self_term =
            providers.iter().map(|p| p.info()).filter(|p| p.self_terminates).map(|p| p.id).collect();
        let core = Core {
            data_dir: data_dir.to_path_buf(),
            providers,
            tuning,
            connections: Connections::new(&dir, lock.clone()),
            ledger: Ledger::new(&dir, lock, self_term),
            offers: Mutex::default(),
            halt: Halt::default(),
        };
        Cloud { core: Arc::new(core), threads: Mutex::default() }
    }

    crate::util::delegate_methods! {
        /// Lists registered cloud providers.
        pub fn providers(&self) -> Vec<CloudProvider> => self.core.providers.iter().map(|p| p.info()).collect();
        /// Lists configured cloud connections.
        pub fn connections(&self) -> Result<Vec<CloudConnection>> => Ok(self.core.connections.list()?.iter().map(|c| self.api(c)).collect());
        /// Lists tracked cloud instances.
        pub fn instances(&self) -> Vec<CloudInstance> => self.core.ledger.list();
        /// Attempts a single termination pass for cloud instance `id`.
        pub fn terminate(&self, id: &str) -> Result<CloudInstance> => self.core.terminate_once(id);
        /// Lists GPU offers for connection `id`, optionally refreshing cache.
        pub fn offers(&self, id: &str, refresh: bool) -> Result<CloudOfferList> => self.core.offers(&self.core.connected(id)?, refresh);
        fn api(&self, c: &Stored) -> CloudConnection => c.api(self.core.provider(&c.provider).ok().map(|p| p.info()).as_ref());
        fn track_thread(&self, thread: Background) { let mut threads = self.threads.lock().unwrap(); threads.retain(|t| !t.has_ended()); threads.push(thread); }
        /// Removes connection `id` after verifying it is not in use.
        pub fn disconnect(&self, id: &str) -> Result<()> { self.core.connections.remove(id, || self.core.in_use(id))?; self.core.offers.lock().unwrap().remove(id); Ok(()) }
        /// Validates compute limits and resolves the connection and offer target.
        pub(crate) fn target(&self, compute: &Compute) -> Result<(Connected, CloudOffer)> { check_limits(compute)?; let c = self.core.connected(&compute.connection_id)?; bail_if!(compute.swarm_size > 1 && !c.provider.supports_swarm(), Error::invalid_config("compute.swarm_size above 1 requires Google Colab")); let offer = find_offer(self.core.offers(&c, false)?.offers, compute)?; Ok((c, offer)) }
        /// Starts or recovers a cloud detector training executor thread.
        pub(crate) fn start(&self, job: Job, mode: Mode) -> Result<()> { let lock = files::try_lock_run_io(job.entry.dir(), job.entry.id())?; if mode == Mode::Recover && !job.entry.follow() { return Ok(()); } let handle = executor::spawn(self.core.clone(), job, lock, mode).map_err(|e| Error::internal(format!("could not start the cloud run's thread: {e}")))?; self.track_thread(handle); Ok(()) }
        /// Starts a cloud world-model training executor thread.
        pub(crate) fn start_world(&self, job: WorldJob) -> Result<()> { let lock = files::try_lock_run_io(job.entry.dir(), job.entry.id())?; let handle = world::spawn(self.core.clone(), job, lock).map_err(|e| Error::internal(format!("could not start the cloud world run's thread: {e}")))?; self.track_thread(handle); Ok(()) }
    }

    pub fn connect(&self, req: ConnectCloud) -> Result<CloudConnection> {
        let provider = self.core.provider(&req.provider)?;
        let info = provider.info();
        if let Some(unknown) = req.values.keys().find(|k| !info.fields.iter().any(|f| &f.key == *k)) {
            let fields: Vec<&str> = info.fields.iter().map(|f| f.key.as_str()).collect();
            let msg = format!("{} has no field `{unknown}`", info.name);
            return Err(Error::invalid_body(msg).hint(format!("its fields are {}", fields.join(", "))));
        }
        let values = Values::from(req.values);
        let account = provider.check(&values).map_err(provider_error(info.provisions))?;
        let stored = self.core.connections.add(&info, &req.name, values, account)?;
        tracing::info!(connection = %stored.id, provider = %stored.provider, "cloud connection made");
        Ok(stored.api(Some(&info)))
    }

    pub fn check(&self, id: &str) -> Result<CloudConnection> {
        let stored = self.core.connections.get(id)?;
        let (result, info) = match self.core.provider(&stored.provider) {
            Ok(p) => (p.check(&stored.values()), Some(p.info())),
            Err(e) => (Err(folo_cloud::Error::new(folo_cloud::ErrorKind::Invalid, e.body.message)), None),
        };
        let stored = self.core.connections.update(id, |c| c.checked(result, info.as_ref()))?;
        Ok(stored.api(info.as_ref()))
    }

    pub(crate) fn preemption_status(
        &self,
        entry: &crate::runs::RunEntry,
    ) -> Option<crate::store::CloudPreemptionStatus> {
        let run = entry.run();
        if run.cloud.is_none() && run.config.compute.is_none() {
            return None;
        }
        let ps = state::Private::load(entry.dir());
        Some(crate::store::CloudPreemptionStatus {
            retries: ps.preemptions,
            max_retries: entry.max_preempt_retries().unwrap_or(self.core.tuning.max_preemption_retries),
            recovering: ps.recovering_preemption && run.status.is_active(),
            preempted_instances: ps.prior_instance_ids,
        })
    }

    pub(crate) fn recover_and_reap(&self, runs: &crate::runs::Runs) {
        for entry in runs.entries() {
            let run = entry.run();
            let Some(compute) = run.config.compute.as_ref().filter(|_| run.status.is_active()) else {
                continue;
            };
            let started = match self.core.connected(&compute.connection_id) {
                Ok(connected) => {
                    self.start(Job { entry: entry.clone(), connected, upload: None }, Mode::Recover)
                }
                Err(e) => executor::abandon(&self.core, &entry, &e.body.message),
            };
            if let Err(e) = started {
                tracing::info!(run = %run.id, "not following the cloud run: {}", e.body.message);
            }
        }
        match reaper::spawn(self.core.clone()) {
            Ok(h) => self.track_thread(h),
            Err(e) => tracing::error!("could not start the cloud reaper: {e}"),
        }
    }

    /// Signals background threads to halt and waits up to [`SHUTDOWN_WAIT`] for them to finish.
    pub fn shutdown(&self) {
        self.core.halt.set();
        let threads = std::mem::take(&mut *self.threads.lock().unwrap());
        let deadline = Instant::now() + SHUTDOWN_WAIT;
        let left = threads.iter().filter(|t| !t.ends_by(deadline)).count();
        if left > 0 {
            tracing::warn!("{left} cloud threads did not stop within {} s", SHUTDOWN_WAIT.as_secs());
        }
    }
}

impl Drop for Cloud {
    fn drop(&mut self) {
        self.shutdown();
    }
}

crate::util::delegate_methods! {
    /// Maps a cloud offer to a synthetic throughput device identifier.
    pub(crate) fn estimate_device(offer: &CloudOffer) -> crate::throughput::DeviceId { let device = if offer.id == folo_cloud::remote::CPU_OFFER { "cpu:cloud" } else { "gpu:cloud" }; crate::throughput::DeviceId { device: device.into(), device_name: offer.gpu.clone() } }
    /// Looks up the requested offer id in `offers`.
    pub(crate) fn find_offer(offers: Vec<CloudOffer>, compute: &Compute) -> Result<CloudOffer> { offers.into_iter().find(|o| o.id == compute.offer_id).ok_or_else(|| Error::not_found("offer", &compute.offer_id).hint(format!("GET /api/cloud/connections/{}/offers lists what the connection can run on now", compute.connection_id))) }
    /// Validates `config.device` when `compute` is set.
    pub(crate) fn check_device(config: &folo_api::TrainConfig) -> Result<()> { if config.device == "hybrid" { return if config.compute.as_ref().is_some_and(|c| c.swarm_size == 2) { Ok(()) } else { Err(Error::invalid_config("hybrid training needs compute.swarm_size = 2")) }; } else if matches!(config.device.trim().to_ascii_lowercase().as_str(), "" | "auto") { return Ok(()); } Err(Error::invalid_config(format!("device is `{}`, but a cloud run trains on the device its worker picks", config.device)).hint("leave `device` out (or set it to auto) when `compute` is set")) }
}

pub(crate) fn swarm_estimate(mut e: folo_api::RunEstimate, size: u32, hybrid: bool) -> folo_api::RunEstimate {
    e.device = "cloud".into();
    let (devices, billing) = if hybrid {
        ("Local GPU + Colab GPU".to_string(), "One Colab runtime uses compute units.".to_string())
    } else {
        (format!("{size} Colab GPUs"), format!("Each of {size} Colab runtimes uses compute units."))
    };
    e.device_name = format!("{devices} (single GPU reference)");
    e.basis.note = format!(
        "Single GPU reference only. {billing} Startup, data transfer, averaging and the slowest worker determine the swarm's actual time. {}",
        e.basis.note
    );
    if e.cli.is_none() {
        e.basis.note.push_str(" The cloud CLI cannot repeat all settings. Use the run API instead.");
    }
    e.cost = None;
    e
}

pub(crate) fn cloud_estimate(
    mut e: folo_api::RunEstimate,
    offer: &CloudOffer,
    max_hours: f32,
) -> folo_api::RunEstimate {
    (e.device, e.device_name) = ("cloud".into(), offer.gpu.clone());
    e.basis.note = format!(
        "{}; a cloud run's time is the reference machine's, and the offer's {} may be faster or slower",
        e.basis.note, offer.gpu
    );
    let usd = |s: f64, p: f64| (s / 3600.0 * p * 100.0).round() / 100.0;
    e.cost = offer.price_per_hour.map(|p| folo_api::CostEstimate {
        price_per_hour: p,
        est_usd: usd(e.est_total_s, p),
        est_usd_low: usd(e.est_total_s_low, p),
        est_usd_high: usd(e.est_total_s_high, p),
        max_usd: usd(max_hours as f64 * 3600.0, p),
    });
    e
}

pub(crate) fn check_limits(compute: &Compute) -> Result<()> {
    bail_if!(
        !(1..=folo_api::MAX_SWARM_SIZE).contains(&compute.swarm_size),
        Error::invalid_config(format!("compute.swarm_size must be in 1..={}", folo_api::MAX_SWARM_SIZE))
    );
    bail_if!(
        !(MIN_MAX_HOURS..=MAX_MAX_HOURS).contains(&compute.max_hours),
        Error::invalid_config(format!(
            "compute.max_hours must be in {MIN_MAX_HOURS}..={MAX_MAX_HOURS}, got {}",
            compute.max_hours
        ))
    );
    if let Some(gb) = compute.disk_gb.filter(|gb| !DISK_GB.contains(gb)) {
        return Err(Error::invalid_config(format!(
            "compute.disk_gb must be in {}..={}, got {gb}",
            DISK_GB.start(),
            DISK_GB.end()
        )));
    }
    Ok(())
}

pub(crate) fn run_cloud(compute: &Compute, connected: &Connected, offer: CloudOffer) -> RunCloud {
    let info = connected.provider.info();
    RunCloud {
        connection_id: compute.connection_id.clone(),
        provider: info.id,
        offer,
        instance_id: None,
        phase: if info.provisions { CloudPhase::Provisioning } else { CloudPhase::Booting },
        progress: None,
        max_hours: compute.max_hours,
        deadline: None,
        cost_usd: None,
        synced: None,
        ended_in: None,
        unanswered_since: None,
    }
}

#[cfg(test)]
pub(crate) mod test_util {
    use folo_api::{CloudAvailability, CloudField, CloudOffer, CloudProvider, ConnectCloud};
    use folo_cloud::{Account, Provider, Values};

    use super::Cloud;

    pub(crate) fn test_field(key: &str, secret: bool, required: bool) -> CloudField {
        CloudField { key: key.into(), label: key.into(), secret, required, placeholder: None, help: None }
    }

    pub(crate) fn test_provider_info(id: &str, name: &str) -> CloudProvider {
        CloudProvider {
            id: id.into(),
            name: name.into(),
            about: String::new(),
            docs_url: None,
            fields: vec![test_field("api_key", true, true)],
            provisions: true,
            self_terminates: false,
        }
    }

    pub(crate) fn test_offer(price: Option<f64>) -> CloudOffer {
        CloudOffer {
            id: "o".into(),
            gpu: "G".into(),
            gpu_count: 1,
            vram_bytes: 0,
            price_per_hour: price,
            region: None,
            detail: None,
            availability: CloudAvailability::High,
        }
    }

    pub(crate) fn connect_test(cloud: &Cloud, provider: &str) -> folo_api::CloudConnection {
        let values = [("api_key".into(), "key-0123456789".into())].into_iter().collect();
        cloud.connect(ConnectCloud { provider: provider.into(), name: String::new(), values }).unwrap()
    }

    pub(crate) struct StubProvider;
    impl Provider for StubProvider {
        crate::util::delegate_methods! {
            fn info(&self) -> CloudProvider => test_provider_info("stub", "Stub");
            fn check(&self, _v: &Values) -> folo_cloud::Result<Account> => Ok(Account::default());
            fn offers(&self, _v: &Values) -> folo_cloud::Result<Vec<CloudOffer>> => Ok(Vec::new());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_util::{StubProvider, connect_test, test_offer};
    use super::*;
    use folo_api::CloudInstanceStatus;

    #[test]
    fn a_provider_error_points_where_its_provider_is_fixed() {
        let hint = |k, p| provider_error(p)(folo_cloud::Error::new(k, "x")).body.hint.unwrap_or_default();
        assert!(hint(folo_cloud::ErrorKind::Auth, true).contains("provider's console"));
        assert!(hint(folo_cloud::ErrorKind::Auth, false).contains("`--token`"));
        assert!(hint(folo_cloud::ErrorKind::Unavailable, true).contains("provider's API"));
        let r = hint(folo_cloud::ErrorKind::Unavailable, false);
        assert!(r.contains("the server runs") && !r.contains("provider"));
    }

    #[test]
    fn disconnect_does_not_deadlock_when_expired_ended_instance_exists() {
        let dir = folo_test_support::TestDir::new("cloud-disconnect-expired");
        let cloud = Arc::new(Cloud::with(&dir, vec![Arc::new(StubProvider)], Tuning::default()));
        let conn = connect_test(&cloud, "stub");
        let inst =
            cloud.core.ledger.create(&conn.id, "stub", "run_old", &test_offer(None), None, None).unwrap();
        let exp = rfc3339(unix_now() - KEEP_ENDED.as_secs_f64() - 60.0);
        cloud
            .core
            .ledger
            .update(&inst.id, |i| (i.status, i.ended) = (CloudInstanceStatus::Terminated, Some(exp)))
            .unwrap();

        let (tx, rx) = std::sync::mpsc::channel();
        let (c, id) = (cloud.clone(), conn.id.clone());
        let h = std::thread::spawn(move || {
            let _ = tx.send(c.disconnect(&id));
        });
        rx.recv_timeout(Duration::from_secs(2)).expect("disconnect deadlocked").unwrap();
        h.join().unwrap();
        assert!(cloud.connections().unwrap().is_empty());
    }

    /// A thread that ends as soon as it is asked to must not be waited for in steps. Steps of 20 ms cannot be faster
    /// than that, so one fast try is enough, however busy the machine is during the others.
    #[test]
    fn shutdown_returns_as_soon_as_the_threads_have_ended() {
        let mut took = Vec::new();
        while took.iter().all(|t| *t >= Duration::from_millis(15)) {
            assert!(took.len() < 20, "{took:?}");
            let dir = folo_test_support::TestDir::new("cloud-shutdown");
            let cloud = Cloud::with(&dir, vec![Arc::new(StubProvider)], Tuning::default());
            cloud.track_thread(reaper::spawn(cloud.core.clone()).unwrap());
            let t0 = Instant::now();
            cloud.shutdown();
            took.push(t0.elapsed());
            assert!(cloud.threads.lock().unwrap().is_empty() && Arc::strong_count(&cloud.core) == 1);
        }
    }
}
