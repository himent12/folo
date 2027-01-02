//! The cloud test harness: in-process `TestCloud` provider, HTTP proxy gates, `Env` fixture, and polling helpers.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use folo_cloud::{Account, ErrorKind, InstanceState, LaunchSpec, Provider, Values};
use folo_server::api::*;
use folo_server::cloud::Tuning;
use folo_server::store::{LogsQuery, MetricsQuery, RunOptions};
use folo_server::{Options, RealStore, Server, Store, Token};
use folo_test_support::TestDir;
use serde_json::{Value, json};

pub(super) use super::common::{Live, patch_json, wait_sync};

const TIMEOUT: Duration = Duration::from_secs(600);
pub(super) const SECRET: &str = "test-secret-key-0123456789";

/// Explicit local acceptance only. All HTTP workers share the host GPU (docs/CLOUD.md).
fn gpu_acceptance() -> bool {
    static GPU: OnceLock<bool> = OnceLock::new();
    *GPU.get_or_init(|| {
        let enabled = std::env::var("FOLO_TEST_CLOUD_GPU").as_deref() == Ok("1");
        if enabled {
            folo_gpu::context::request_tensor_cores();
        } else {
            // SAFETY: called before spawning threads. Other cloud tests synchronize via this OnceLock.
            unsafe { std::env::set_var("FOLO_GPU_ADAPTER", "folo-cloud-tests-no-such-adapter") };
        }
        enabled
    })
}

crate::test_fns! {
    /// Initializes GPU acceptance mode once for cloud tests (disabling GPU unless opted in).
    pub(super) fn no_gpu() => { gpu_acceptance(); };
    /// Builds a [`TestCloud`] offer fixture with the given availability.
    pub(super) fn offer(id: &str, availability: CloudAvailability) -> CloudOffer => CloudOffer { id: id.into(), gpu: "Test GPU".into(), gpu_count: 1, vram_bytes: 8 << 30, price_per_hour: Some(0.36), region: Some("loopback".into()), detail: None, availability };
    /// Opens a control-plane [`RealStore`] wired to `cloud` and `tuning`.
    pub(super) fn plane(home: &Path, cloud: &Arc<TestCloud>, tuning: Tuning) -> Arc<RealStore> => Arc::new(RealStore::open_with_cloud(home.to_path_buf(), vec![cloud.clone() as Arc<dyn Provider>], tuning).recheck_every(Duration::ZERO));
    /// Creates the default 5-image 64px synthetic dataset in `store`.
    pub(super) fn dataset(store: &RealStore) -> Dataset => store.create_synthetic(SyntheticDataset { name: "tiny".into(), images: 5, classes: vec!["circle".into(), "square".into()], imgsz: 64, seed: 5 }).unwrap();
    /// Connects `store` to the `"test"` cloud provider with [`SECRET`].
    pub(super) fn connect(store: &RealStore) -> CloudConnection => store.connect_cloud(ConnectCloud { provider: "test".into(), name: String::new(), values: BTreeMap::from([("api_key".into(), SECRET.into())]) }).unwrap();
    /// Builds a small cloud [`TrainConfig`] targeting `cpu@test`.
    pub(super) fn cloud_run(ds: &Dataset, conn: &str, epochs: u32) -> TrainConfig => serde_json::from_value(json!({ "dataset_id": ds.id, "epochs": epochs, "batch": 2, "imgsz": 64, "augment": { "close_mosaic": 1 }, "compute": { "connection_id": conn, "offer_id": "cpu@test" } })).unwrap();
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Call {
    Check,
    Balance,
    Offers,
    Launch,
    State,
    Find,
    Terminate,
}

#[derive(Clone, Debug)]
pub(super) enum Fault {
    Fail(ErrorKind),
    LostAnswer,
    Hidden,
    Panic,
}

/// Changes a part of a file on its way.
pub(super) type Damage = fn(&mut [u8]);

#[derive(Default)]
pub(super) struct Gates {
    pub(super) uploads: AtomicBool,
    pub(super) uploads_held: AtomicU32,
    pub(super) old: AtomicBool,
    pub(super) no_folo2: AtomicBool,
    pub(super) down: AtomicBool,
    pub(super) cut_after_weights: AtomicBool,
    pub(super) cut: AtomicBool,
    pub(super) weights: AtomicBool,
    pub(super) weights_held: AtomicU32,
    /// For weights files.
    pub(super) damage: Mutex<Option<Damage>>,
    /// `weights` and `damage` leave `last.folo` alone.
    pub(super) best_only: AtomicBool,
    pub(super) metrics: AtomicBool,
    pub(super) metrics_held: AtomicU32,
    pub(super) metrics_down: AtomicBool,
    pub(super) stop_requests: AtomicU32,
}

async fn hold_while(flag: &AtomicBool, counter: &AtomicU32) {
    if flag.load(Ordering::SeqCst) {
        counter.fetch_add(1, Ordering::SeqCst);
        while flag.load(Ordering::SeqCst) {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }
}

async fn proxy_gate(
    State((gone, g)): State<(Arc<AtomicBool>, Arc<Gates>)>,
    req: Request,
    next: Next,
) -> Response {
    let path = req.uri().path();
    let weights = path.ends_with("/weights")
        && !(g.best_only.load(Ordering::SeqCst) && path.ends_with("-last/weights"));
    if path.ends_with("/metrics") {
        hold_while(&g.metrics, &g.metrics_held).await;
        if g.metrics_down.load(Ordering::SeqCst) {
            return StatusCode::SERVICE_UNAVAILABLE.into_response();
        }
    }
    if path.ends_with("/stop") {
        g.stop_requests.fetch_add(1, Ordering::SeqCst);
    }
    if weights {
        hold_while(&g.weights, &g.weights_held).await;
    }
    if gone.load(Ordering::SeqCst) {
        return (StatusCode::BAD_GATEWAY, "proxy: the instance is gone").into_response();
    }
    if g.down.load(Ordering::SeqCst) {
        return StatusCode::NOT_FOUND.into_response();
    }
    if g.cut_after_weights.load(Ordering::SeqCst) {
        if path.ends_with("/weights") {
            g.cut.store(true, Ordering::SeqCst);
        } else if g.cut.load(Ordering::SeqCst) {
            return (StatusCode::BAD_GATEWAY, "proxy: no route to the instance").into_response();
        }
    }
    if path.starts_with("/api/uploads") {
        hold_while(&g.uploads, &g.uploads_held).await;
    }
    if path == "/api/system" && g.old.load(Ordering::SeqCst) {
        let sys = json!({ "cpu": { "name": "c", "threads": 1, "util": 0.0 },
                          "memory": { "used_bytes": 0, "total_bytes": 0 }, "gpus": [],
                          "features": ["queue_control"] });
        return axum::Json(sys).into_response();
    }
    let damage = *g.damage.lock().unwrap();
    let damage = damage.filter(|_| weights);
    let res = filter_folo2(req, next, &g.no_folo2).await;
    let Some(damage) = damage.filter(|_| res.status().is_success()) else { return res };
    let (head, body) = res.into_parts();
    let mut part = axum::body::to_bytes(body, usize::MAX).await.unwrap().to_vec();
    damage(&mut part);
    Response::from_parts(head, part.into())
}

async fn filter_folo2(req: Request, next: Next, strip: &AtomicBool) -> Response {
    let advertises_features = matches!(req.uri().path(), "/api/system" | "/api/health");
    let res = next.run(req).await;
    if advertises_features && strip.load(Ordering::SeqCst) {
        let status = res.status();
        let bytes = axum::body::to_bytes(res.into_body(), usize::MAX).await.unwrap();
        if let Ok(mut v) = serde_json::from_slice::<Value>(&bytes) {
            if let Some(arr) = v.get_mut("features").and_then(Value::as_array_mut) {
                arr.retain(|f| f != folo_server::store::FEATURE_FOLO2_ARCH);
            }
            return (status, axum::Json(v)).into_response();
        }
        return (status, bytes).into_response();
    }
    res
}

struct Instance {
    name: String,
    store: Arc<RealStore>,
    url: String,
    live: Option<Live>,
    gone: Arc<AtomicBool>,
    starting: u32,
}

#[derive(Default)]
struct Script {
    calls: Vec<(Call, String)>,
    faults: Vec<(Call, Fault, usize)>,
    held: HashMap<Call, usize>,
    instances: BTreeMap<String, Instance>,
    launched: u32,
    stopped: Vec<Live>,
    hidden: HashSet<String>,
    find_fails: BTreeMap<String, Vec<usize>>,
    find_hides: BTreeMap<String, Vec<usize>>,
}

pub(super) struct TestCloud {
    root: PathBuf,
    script: Mutex<Script>,
    released: Condvar,
    pub(super) gates: Arc<Gates>,
    hold_epochs: AtomicBool,
    pub(super) starting: AtomicU32,
    pub(super) swarm: AtomicBool,
    pub(super) quota: AtomicU32,
}

impl TestCloud {
    /// Creates a new in-process [`TestCloud`] rooted at `root`.
    pub(super) fn new(root: &Path) -> Arc<Self> {
        Arc::new(Self {
            root: root.to_path_buf(),
            script: Mutex::default(),
            released: Condvar::new(),
            gates: Arc::default(),
            hold_epochs: AtomicBool::new(false),
            starting: AtomicU32::new(1),
            swarm: AtomicBool::new(false),
            quota: AtomicU32::new(u32::MAX),
        })
    }

    crate::test_fns! {
        pub(super) fn fail(&self, call: Call, fault: Fault, times: usize) => self.script.lock().unwrap().faults.push((call, fault, times));
        pub(super) fn clear(&self, call: Call) => self.script.lock().unwrap().faults.retain(|f| f.0 != call);
        pub(super) fn hold(&self, call: Call) => self.hold_after(call, 0);
        pub(super) fn hold_after(&self, call: Call, count: usize) => { self.script.lock().unwrap().held.insert(call, count); };
        pub(super) fn release(&self, call: Call) => { self.script.lock().unwrap().held.remove(&call); self.released.notify_all(); };
        pub(super) fn calls(&self, call: Call) -> usize => self.script.lock().unwrap().calls.iter().filter(|c| c.0 == call).count();
        pub(super) fn calls_with(&self, call: Call, arg: &str) -> usize => self.script.lock().unwrap().calls.iter().filter(|c| c.0 == call && c.1 == arg).count();
        pub(super) fn live(&self) -> usize => self.script.lock().unwrap().instances.values().filter(|i| i.live.is_some()).count();
        pub(super) fn worker(&self, n: usize) -> Arc<RealStore> => self.script.lock().unwrap().instances.values().nth(n).expect("launched").store.clone();
        pub(super) fn hold_epochs(&self, on: bool) => { self.hold_epochs.store(on, Ordering::SeqCst); for i in self.script.lock().unwrap().instances.values() { i.store.hold_runs_after_epochs(on); } };
        pub(super) fn script_find(&self, name: &str, fails: &[usize], hides: &[usize]) => { let mut s = self.script.lock().unwrap(); s.find_fails.insert(name.into(), fails.to_vec()); s.find_hides.insert(name.into(), hides.to_vec()); };
        pub(super) fn hide(&self, name: &str, hidden: bool) => { let mut s = self.script.lock().unwrap(); if hidden { s.hidden.insert(name.into()); } else { s.hidden.remove(name); } };
        pub(super) fn kill(&self, n: usize) => { let r = self.script.lock().unwrap().instances.keys().nth(n).expect("launched").clone(); self.stop_instance(&r); };
    }
    pub(super) fn launch_raw(&self, name: &str, lifetime_s: u64) -> String {
        let values = Values::from(BTreeMap::from([("api_key".into(), SECRET.into())]));
        let spec = LaunchSpec {
            name: name.into(),
            offer_id: "cpu@test".into(),
            disk_gb: 20,
            token: "t".into(),
            lifetime_s,
            worker_base_url: "http://x".into(),
        };
        self.launch(&values, &spec).unwrap()
    }

    fn call(&self, call: Call, arg: &str) -> folo_cloud::Result<bool> {
        let mut s = self.script.lock().unwrap();
        s.calls.push((call, arg.into()));
        while s.held.get(&call).is_some_and(|n| s.calls.iter().filter(|(c, _)| *c == call).count() > *n) {
            s = self.released.wait(s).unwrap();
        }
        let Some(i) = s.faults.iter().position(|f| f.0 == call) else { return Ok(false) };
        let fault = s.faults[i].1.clone();
        s.faults[i].2 -= 1;
        if s.faults[i].2 == 0 {
            s.faults.remove(i);
        }
        drop(s);
        match fault {
            Fault::Fail(k) => Err(folo_cloud::Error::new(k, format!("the test cloud refuses {call:?}"))),
            Fault::LostAnswer | Fault::Hidden => Ok(true),
            Fault::Panic => panic!("the test cloud panics in {call:?}"),
        }
    }

    fn stop_instance(&self, r: &str) {
        let store = {
            let mut s = self.script.lock().unwrap();
            let Some(i) = s.instances.get_mut(r) else { return };
            i.gone.store(true, Ordering::SeqCst);
            let (live, store) = (i.live.take(), i.store.clone());
            s.stopped.extend(live);
            store
        };
        store.shutdown();
    }
}

impl Drop for TestCloud {
    fn drop(&mut self) {
        let refs: Vec<String> = self.script.lock().unwrap().instances.keys().cloned().collect();
        for r in refs {
            self.stop_instance(&r);
        }
    }
}

impl Provider for TestCloud {
    fn info(&self) -> CloudProvider {
        CloudProvider {
            id: "test".into(),
            name: "Test cloud".into(),
            about: "In-process workers for the control plane's tests.".into(),
            docs_url: None,
            fields: vec![CloudField {
                key: "api_key".into(),
                label: "API key".into(),
                secret: true,
                required: true,
                placeholder: None,
                help: None,
            }],
            provisions: true,
            self_terminates: false,
        }
    }
    fn check(&self, values: &Values) -> folo_cloud::Result<Account> {
        self.call(Call::Check, "")?;
        if values.require("api_key")?.contains("bad") {
            return Err(folo_cloud::Error::new(ErrorKind::Auth, "the test cloud rejects this key"));
        }
        Ok(Account { label: Some("tester@example.com".into()), balance_usd: Some(12.5), note: None })
    }
    crate::test_fns! {
        fn supports_swarm(&self) -> bool => self.swarm.load(Ordering::SeqCst);
        fn check_swarm_balance(&self, _v: &Values) -> folo_cloud::Result<()> => self.call(Call::Balance, "").map(drop);
        fn offers(&self, _v: &Values) -> folo_cloud::Result<Vec<CloudOffer>> => { self.call(Call::Offers, "")?; Ok(vec![offer("cpu@test", CloudAvailability::High), offer("none@test", CloudAvailability::None)]) };
    }
    fn launch_swarm_worker(
        &self,
        values: &Values,
        spec: &LaunchSpec,
        _: &dyn Fn() -> bool,
    ) -> folo_cloud::Result<String> {
        self.launch(values, spec)
    }
    fn launch(&self, _: &Values, spec: &LaunchSpec) -> folo_cloud::Result<String> {
        let lost = self.call(Call::Launch, &spec.name)?;
        if spec.offer_id != "cpu@test" {
            return Err(folo_cloud::Error::new(ErrorKind::Refused, "no capacity for this offer"));
        }
        let mut s = self.script.lock().unwrap();
        if s.launched >= self.quota.load(Ordering::SeqCst) {
            return Err(folo_cloud::Error::new(ErrorKind::Refused, "runtime quota exhausted"));
        }
        s.launched += 1;
        let r = format!("pod-{}", s.launched);
        let device = if gpu_acceptance() { "gpu:0" } else { "cpu" };
        let store = RealStore::open(self.root.join(&r)).recheck_every(Duration::ZERO).device(device);
        let store = Arc::new(if self.supports_swarm() { store.loopback_swarm_worker() } else { store });
        store.hold_runs_after_epochs(self.hold_epochs.load(Ordering::SeqCst));
        let gone_flag = Arc::new(AtomicBool::new(false));
        let router = Server::new(
            store.clone(),
            Options { token: Token::new(spec.token.clone()), ..Options::default() },
        )
        .router()
        .layer(axum::middleware::from_fn_with_state((gone_flag.clone(), self.gates.clone()), proxy_gate));
        let live = Live::start(router);
        let inst = Instance {
            name: spec.name.clone(),
            store,
            url: live.url.clone(),
            live: Some(live),
            gone: gone_flag,
            starting: self.starting.load(Ordering::SeqCst),
        };
        s.instances.insert(r.clone(), inst);
        if lost {
            return Err(folo_cloud::Error::new(ErrorKind::Unavailable, "the launch answer was lost"));
        }
        Ok(r)
    }
    fn state(&self, _: &Values, r: &str) -> folo_cloud::Result<InstanceState> {
        let hide_loss = self.call(Call::State, r)?;
        let mut s = self.script.lock().unwrap();
        Ok(match s.instances.get_mut(r) {
            Some(i) if i.live.is_some() && i.starting > 0 => {
                i.starting -= 1;
                InstanceState::Starting
            }
            Some(i) if i.live.is_some() || hide_loss => InstanceState::running(i.url.clone()),
            _ => InstanceState::Gone,
        })
    }
    fn find(&self, _: &Values, name: &str) -> folo_cloud::Result<Vec<String>> {
        if self.call(Call::Find, name)? {
            return Ok(Vec::new());
        }
        let s = self.script.lock().unwrap();
        let n = s.calls.iter().filter(|c| c.0 == Call::Find && c.1 == name).count();
        if s.find_fails.get(name).is_some_and(|f| f.contains(&n)) {
            return Err(folo_cloud::Error::new(ErrorKind::Unavailable, "the test cloud does not answer"));
        }
        let hidden = s.hidden.contains(name) || s.find_hides.get(name).is_some_and(|h| h.contains(&n));
        Ok(s.instances
            .iter()
            .filter(|(_, i)| i.name == name && i.live.is_some() && !hidden)
            .map(|(r, _)| r.clone())
            .collect())
    }
    fn terminate(&self, _: &Values, r: &str) -> folo_cloud::Result<()> {
        self.call(Call::Terminate, r)?;
        self.stop_instance(r);
        Ok(())
    }
}

/// Fast cloud polling/reaper [`Tuning`] for deterministic integration tests.
pub(super) fn fast() -> Tuning {
    Tuning {
        poll: Duration::from_millis(20),
        poll_max: Duration::from_millis(100),
        boot_timeout: Duration::from_secs(30),
        remote_boot_timeout: Duration::from_secs(10),
        checkpoint_every: Duration::ZERO,
        reaper_every: Duration::from_millis(100),
        lost_grace: Duration::from_millis(400),
        release_wait: Duration::from_millis(500),
        require_gpu: gpu_acceptance(),
        max_run: None,
        max_preemption_retries: 3,
        preemption_backoff: Duration::from_millis(50),
        ..Tuning::default()
    }
}

async fn remote_gate(
    State((gates, worker)): State<(Arc<RemoteGates>, Arc<RealStore>)>,
    req: Request,
    next: Next,
) -> Response {
    if req.method() == axum::http::Method::POST && req.uri().path() == "/api/runs" {
        if gates.busy.swap(false, Ordering::SeqCst) {
            return (StatusCode::SERVICE_UNAVAILABLE, "proxy: busy").into_response();
        }
        if gates.lose.swap(false, Ordering::SeqCst) {
            let _created = next.run(req).await;
            while worker.list_runs().unwrap().iter().any(|r| r.status.is_active()) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            return (StatusCode::BAD_GATEWAY, "proxy: the answer was lost").into_response();
        }
    }
    filter_folo2(req, next, &gates.no_folo2).await
}

#[derive(Default)]
pub(super) struct RemoteGates {
    pub(super) busy: AtomicBool,
    pub(super) lose: AtomicBool,
    pub(super) no_folo2: AtomicBool,
}

/// CPU worker over loopback, with independently switchable proxy failures.
pub(super) struct RemoteEnv {
    pub(super) store: Arc<RealStore>,
    pub(super) worker: Arc<RealStore>,
    pub(super) gates: Arc<RemoteGates>,
    pub(super) ds: Dataset,
    pub(super) conn: CloudConnection,
    pub(super) home: PathBuf,
    _live: Live,
    _dir: TestDir,
}

impl RemoteEnv {
    crate::test_fns! {
        /// Opens a default loopback remote worker environment.
        pub(super) fn new(tag: &str) -> Self => Self::open(tag, "remote-token-0123456789", false);
        /// Returns the `compute` JSON object targeting this remote worker.
        pub(super) fn remote_compute(&self) -> Value => json!({ "connection_id": self.conn.id, "offer_id": "cpu" });
        /// Builds a [`TrainConfig`] targeting this remote worker.
        pub(super) fn config(&self, epochs: u32, batch: u32, weights: Option<&str>) -> TrainConfig => serde_json::from_value(json!({ "dataset_id": self.ds.id, "epochs": epochs, "batch": batch, "imgsz": 64, "augment": { "close_mosaic": 1 }, "weights": weights, "compute": self.remote_compute() })).unwrap();
    }

    /// Opens a loopback remote worker with custom token and optional FOLO2 feature stripping.
    pub(super) fn open(tag: &str, token: &str, no_folo2: bool) -> Self {
        no_gpu();
        let dir = TestDir::new(tag);
        let worker =
            Arc::new(RealStore::open(dir.join("worker")).recheck_every(Duration::ZERO).device("cpu"));
        let gates = Arc::new(RemoteGates { no_folo2: AtomicBool::new(no_folo2), ..Default::default() });
        let options = Options { token: Token::new(token), ..Options::default() };
        let router = Server::new(worker.clone(), options)
            .router()
            .layer(axum::middleware::from_fn_with_state((gates.clone(), worker.clone()), remote_gate));
        let live = Live::start(router);
        let home = dir.join("home");
        let store = Arc::new(
            RealStore::open_with_cloud(home.clone(), folo_cloud::providers(), fast())
                .recheck_every(Duration::ZERO),
        );
        let ds = dataset(&store);
        let values = BTreeMap::from([("url".into(), live.url.clone()), ("token".into(), token.into())]);
        let conn = store
            .connect_cloud(ConnectCloud { provider: "remote".into(), name: String::new(), values })
            .unwrap();
        Self { store, worker, gates, ds, conn, home, _live: live, _dir: dir }
    }
}

/// Complete test environment (fields ordered so `store` drops before `cloud`, which drops before `dir`).
pub(super) struct Env {
    pub(super) store: Arc<RealStore>,
    pub(super) cloud: Arc<TestCloud>,
    pub(super) ds: Dataset,
    pub(super) conn: CloudConnection,
    pub(super) home: PathBuf,
    pub(super) dir: TestDir,
}

impl Env {
    crate::test_fns! {
        pub(super) fn new(tag: &str) -> Self => Self::tuning(tag, |_| {});
        pub(super) fn start(&self, epochs: u32) -> Run => self.store.create_run(cloud_run(&self.ds, &self.conn.id, epochs)).unwrap();
        pub(super) fn start_opts(&self, epochs: u32, opts: RunOptions) -> Run => self.store.create_run_with_options(cloud_run(&self.ds, &self.conn.id, epochs), opts).unwrap();
        pub(super) fn run(&self, id: &str) -> Run => run_of(&self.store, id);
        pub(super) fn finish(&self, id: &str) -> Run => finished(&self.store, id);
        pub(super) fn metrics(&self, id: &str) -> RunMetrics => self.store.run_metrics(id, &MetricsQuery::default()).unwrap();
        pub(super) fn logged(&self, id: &str, part: &str) -> bool => logged(&self.store, id, part);
        pub(super) fn instances(&self) -> Vec<CloudInstance> => self.store.cloud_instances().unwrap();
        pub(super) fn instance(&self, id: &str) -> Option<CloudInstance> => self.instances().into_iter().find(|i| i.id == id);
        pub(super) fn wait_synced(&self, id: &str) -> String => until("synced", || self.run(id).cloud.and_then(|c| c.synced));
        pub(super) fn weights(&self, id: &str) -> PathBuf => self.home.join("runs").join(id).join("weights");
        pub(super) fn wait_training(&self, id: &str, n: usize) => until(&format!("worker {n} training"), || (self.cloud.calls(Call::Launch) >= n && phase(&self.run(id)) == CloudPhase::Training).then_some(()));
        pub(super) fn start_synced(&self, epochs: u32) -> Run => { self.cloud.hold_epochs(true); let run = self.start(epochs); self.wait_synced(&run.id); run };
    }
    pub(super) fn tuning(tag: &str, f: impl FnOnce(&mut Tuning)) -> Self {
        no_gpu();
        let dir = TestDir::new(tag);
        let home = dir.join("home");
        let cloud = TestCloud::new(&dir.join("workers"));
        let mut tuning = fast();
        f(&mut tuning);
        let store = plane(&home, &cloud, tuning);
        let (ds, conn) = (dataset(&store), connect(&store));
        Self { store, cloud, ds, conn, home, dir }
    }
    pub(super) fn assert_lost(&self, id: &str, launches: usize, needle: &str) -> Run {
        let done = self.finish(id);
        assert_eq!(
            (done.status, done.error_code.as_deref()),
            (RunStatus::Failed, Some("cloud_instance_lost"))
        );
        assert_eq!((self.cloud.calls(Call::Launch), self.cloud.live()), (launches, 0));
        assert!(done.error.as_deref().unwrap().contains(needle), "{:?}", done.error);
        done
    }
}

pub(super) fn until<T>(what: &str, f: impl FnMut() -> Option<T>) -> T {
    wait_sync(what, TIMEOUT, f)
}
crate::test_fns! {
    pub(super) fn wait_lock(home: &Path, id: &str) => { let l = home.join("runs").join(id).join("cloud.lock"); until("run let go", || std::fs::File::open(&l).ok()?.try_lock().ok()); };
    pub(super) fn run_of(store: &RealStore, id: &str) -> Run => store.get_run(id).unwrap();
    pub(super) fn phase(r: &Run) -> CloudPhase => r.cloud.as_ref().expect("cloud run").phase;
    pub(super) fn log_of(store: &RealStore, id: &str) -> Vec<LogLine> => store.run_logs(id, &LogsQuery::last(5000)).unwrap().lines;
    pub(super) fn logged(store: &RealStore, id: &str, part: &str) -> bool => log_of(store, id).iter().any(|l| l.message.contains(part));
    pub(super) fn steps(m: &RunMetrics) -> Vec<u64> => m.steps.iter().map(|s| s.step).collect();
    pub(super) fn epochs(m: &RunMetrics) -> Vec<u32> => m.epochs.iter().map(|e| e.epoch).collect();
    pub(super) fn resume(store: &RealStore, id: &str, extra: Value) -> Run => store.resume_run(id, extra.as_object().unwrap()).unwrap();
    pub(super) fn unix_now() -> f64 => std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64();
}

pub(super) fn finished(store: &RealStore, id: &str) -> Run {
    let (mut seen, mut since) = (None, Instant::now());
    loop {
        let r = run_of(store, id);
        if !r.status.is_active() {
            return r;
        }
        let logged = store.run_logs(id, &LogsQuery::last(1)).unwrap().total;
        let cloud = r.cloud.as_ref().map(|c| (c.phase, c.progress, c.synced.clone()));
        let now = Some((r.status, r.step, r.epoch, r.queue_position, cloud, logged));
        if now != seen {
            (seen, since) = (now, Instant::now());
        }
        assert!(since.elapsed() < TIMEOUT, "timed out waiting for {id}: stood still as {seen:?}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

pub(super) fn record(store: &RealStore, id: &str) -> std::thread::JoinHandle<Vec<RunEvent>> {
    let mut events = store.subscribe(id).unwrap().events;
    std::thread::spawn(move || {
        let mut seen = Vec::new();
        while let Ok(ev) = events.blocking_recv() {
            let end = matches!(&ev, RunEvent::Status(s) if !s.status.is_active());
            seen.push(ev);
            if end {
                break;
            }
        }
        seen
    })
}

pub(super) fn rfc3339(secs: f64) -> String {
    let s = secs.floor() as i64;
    let (days, tod) = (s.div_euclid(86_400), s.rem_euclid(86_400));
    let z = days + 719_468;
    let (era, doe) = (z.div_euclid(146_097), z.rem_euclid(146_097));
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", tod / 3600, (tod / 60) % 60, tod % 60)
}
