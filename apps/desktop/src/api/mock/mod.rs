//! In-process fixtures behind [`Backend`]: synthetic datasets, models, runs, live training, and cloud sims.

mod backend;
mod cloud;
mod datasets;
mod events;
mod fixtures;
mod hold;
#[cfg(test)]
pub use hold::Held;
mod predictions;
mod throughput;
mod training;

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use super::time;
use super::*;
use cloud::Ended;
pub(super) use datasets::DatasetFixture;
use training::{Clock, RunFixture, initial_logs};

/// The fixtures' "now": 2026-11-08T07:30:00Z.
pub const MOCK_NOW: i64 = 1_794_123_000;

/// Seconds per training step of a live mock run.
const STEP_DT: f64 = 0.12;

type PixelCache = Mutex<HashMap<(String, String, u32), Arc<Vec<u8>>>>;

/// Fault injection, holds, and inspection state used by tests.
#[derive(Default)]
struct Faults {
    removed: Mutex<HashSet<String>>,
    holds: Mutex<Vec<(&'static str, Arc<hold::Gate>)>>,
    fail_images_from: Mutex<Option<(u32, ApiError, bool)>>,
    image_lists: Mutex<Vec<(String, ImageQuery)>>,
    system_calls: AtomicUsize,
    fail_pixels: AtomicBool,
    fail_metrics: AtomicBool,
    fail_events: AtomicBool,
    data_dir: Option<String>,
    fail_instances: AtomicBool,
    broken: Mutex<HashMap<String, (String, String)>>,
    revisions: Mutex<HashMap<String, String>>,
}

pub struct MockBackend {
    datasets: Vec<DatasetFixture>,
    models: Vec<Model>,
    runs: Arc<Mutex<Vec<RunFixture>>>,
    frozen: bool,
    started: Instant,
    image_cache: PixelCache,
    fail: bool,
    empty: bool,
    fixture_runs: Vec<String>,
    measured: Mutex<(Vec<TrainThroughput>, Vec<InferThroughput>)>,
    connections: Mutex<Vec<CloudConnection>>,
    benches: Arc<super::mock_bench::MockBench>,
    faults: Faults,
    run_archs: Mutex<HashMap<String, String>>,
    model_archs: Mutex<HashMap<String, String>>,
    clock: Clock,
}

const LIVE_ID: &str = "run_a19f";
const CLOUD_SYNCING_ID: &str = "run_c1d0";
const CLOUD_TRAINING_ID: &str = "run_c2e1";
const GPU_NAME: &str = "NVIDIA GeForce RTX 4080 SUPER";
const GPU_DEVICE: &str = "NVIDIA GeForce RTX 4080 SUPER (vulkan)";
const CPU_DEVICE: &str = "AMD Ryzen 9 7950X (32 threads)";
const CPU_NAME: &str = "AMD Ryzen 9 7950X";
const REF_GPU: &str = GPU_NAME;
const REF_CPU: &str = "Intel Core i7-14700KF";
const REF_NOTE: &str =
    "FOLO's measurement on its reference machine (docs/BENCHMARKS.md), scaled by compute to this size";

/// Scales `(w, h)` down to fit within `thumb` on the longest edge; returns `(w, h, scale)`.
pub(super) fn thumb_size(mut w: u32, mut h: u32, thumb: Option<u32>) -> (u32, u32, f32) {
    let mut scale = 1.0f32;
    if let Some(t) = thumb {
        let s = t as f32 / w.max(h) as f32;
        if s < 1.0 {
            scale = s;
            w = ((w as f32 * s).round() as u32).max(1);
            h = ((h as f32 * s).round() as u32).max(1);
        }
    }
    (w, h, scale)
}

macro_rules! ensure {
    ($cond:expr, $err:expr) => {
        if !($cond) {
            return Err($err);
        }
    };
}
pub(in crate::api) use ensure;

fn err(code: &str, msg: impl Into<String>) -> ApiError {
    ApiError::new(code, msg)
}

fn log_line(t: String, level: LogLevel, message: impl Into<String>) -> LogLine {
    LogLine { t, level, message: message.into() }
}

fn find_run<'a>(runs: &'a [RunFixture], id: &str) -> ApiResult<&'a RunFixture> {
    runs.iter().find(|f| f.run.id == id).ok_or_else(|| err("run_not_found", format!("No run {id}")))
}

fn find_run_mut<'a>(runs: &'a mut [RunFixture], id: &str) -> ApiResult<&'a mut RunFixture> {
    runs.iter_mut().find(|f| f.run.id == id).ok_or_else(|| err("run_not_found", format!("No run {id}")))
}

fn unreachable_err() -> ApiError {
    err("server_unreachable", "Could not reach folo serve at 127.0.0.1:7878")
}

impl MockBackend {
    /// `live_step`: where the live run starts. `frozen`: keep the clock still (screenshots).
    pub fn new(live_step: u32, frozen: bool) -> Self {
        Self::build(live_step, frozen, false)
    }

    /// The demo with two cloud runs under way: one uploading its dataset, one training.
    pub fn with_cloud_runs(live_step: u32, frozen: bool) -> Self {
        Self::build(live_step, frozen, true)
    }

    #[allow(dead_code)]
    pub fn without_bench(mut self) -> Self {
        self.benches = Arc::new(super::mock_bench::MockBench::disabled(self.frozen, self.started));
        self
    }

    pub fn failing(mut self) -> Self {
        self.fail = true;
        self
    }

    pub fn empty(mut self) -> Self {
        self.empty = true;
        self
    }

    /// A server whose cloud was never used: no connection, no cloud run, no instance.
    pub fn without_cloud(self) -> Self {
        self.connections.lock().unwrap().clear();
        let mut runs = self.runs.lock().unwrap();
        runs.retain(|f| f.cloud.as_ref().is_none_or(|s| s.released_at().is_some()));
        for f in runs.iter_mut().filter(|f| f.cloud.is_some()) {
            f.cloud = None;
            f.run.config.compute = None;
            f.run.config.device = "gpu:0".into();
            f.run.device = GPU_DEVICE.into();
            f.logs = initial_logs(
                f,
                crate::arch::ModelArch::v1(f.run.config.arch),
                time::parse(&f.run.created).unwrap_or(MOCK_NOW),
            );
        }
        drop(runs);
        self
    }

    fn with_active_cloud(self, mut edit: impl FnMut(&mut RunFixture)) -> Self {
        for f in self.runs.lock().unwrap().iter_mut() {
            if f.cloud.as_ref().is_some_and(|s| s.elapsed() >= s.train_at() && s.released_at().is_none()) {
                edit(f);
            }
        }
        self
    }

    /// The RunPod key revoked, and a training cloud run stopped ten minutes ago with an unconfirmed termination.
    pub fn cloud_trouble(self) -> Self {
        if let Some(c) = self.connections.lock().unwrap().first_mut() {
            c.status = CloudConnectionStatus::Error;
            c.balance_usd = None;
            c.error = Some(
                "RunPod rejected the API key (401 Unauthorized): it was revoked or lost write access to pods."
                    .into(),
            );
            c.checked = Some(time::format(MOCK_NOW - 4 * 60));
        }
        self.with_active_cloud(|f| {
            let sim = f.cloud.as_mut().unwrap();
            sim.ended = Some((sim.elapsed() - 600., Ended::Stopped));
            sim.release_error = Some("RunPod's API answered 502 Bad Gateway".into());
        })
    }

    /// The training cloud run's worker silent for three minutes.
    pub fn cloud_silent(self) -> Self {
        self.with_active_cloud(|f| {
            let sim = f.cloud.as_mut().unwrap();
            sim.silent_since = Some(sim.elapsed() - 180.);
        })
    }

    fn check(&self) -> ApiResult<()> {
        if self.fail {
            Err(unreachable_err()
                .with_hint("Start it with `folo serve`, or choose Built-in demo in Settings."))
        } else {
            Ok(())
        }
    }

    fn list_or_empty<T>(&self, hold: &str, f: impl FnOnce() -> Vec<T>) -> ApiResult<Vec<T>> {
        self.check()?;
        if self.empty {
            return Ok(Vec::new());
        }
        let list = f();
        self.hold_point(hold);
        Ok(list)
    }

    fn take_fault(flag: &AtomicBool) -> ApiResult<()> {
        if flag.swap(false, Ordering::SeqCst) { Err(unreachable_err()) } else { Ok(()) }
    }

    fn fixture(&self, id: &str) -> ApiResult<&DatasetFixture> {
        self.datasets
            .iter()
            .find(|d| d.ds.id == id && !self.is_removed(id))
            .ok_or_else(|| err("dataset_not_found", format!("No dataset with id {id}")))
    }

    fn model(&self, id: &str) -> ApiResult<&Model> {
        self.models
            .iter()
            .find(|m| m.id == id)
            .ok_or_else(|| err("model_not_found", format!("No model {id}")))
    }

    fn pixels_check(&self) -> ApiResult<()> {
        if self.faults.fail_pixels.load(Ordering::SeqCst) {
            return Err(err("bad_response", "folo serve's answer was cut off"));
        }
        Ok(())
    }

    fn is_removed(&self, id: &str) -> bool {
        self.faults.removed.lock().unwrap().contains(id)
    }

    fn current_step(f: &RunFixture) -> u64 {
        let total = f.run.epochs as u64 * f.run.steps_per_epoch;
        if let Some(sim) = &f.cloud {
            return sim.steps().min(total);
        }
        match f.live {
            Some((base, at)) => (base + (at.elapsed().as_secs_f64() / STEP_DT) as u64).min(total),
            None => f.step.min(total),
        }
    }

    fn snapshot(f: &RunFixture) -> Run {
        let mut run = f.run.clone();
        if let Some(sim) = &f.cloud {
            sim.apply(&mut run);
        }
        let (step, total) = (Self::current_step(f), run.epochs as u64 * run.steps_per_epoch);
        run.step = step;
        run.epoch =
            if step == 0 { 0 } else { (((step - 1) / run.steps_per_epoch + 1) as u32).min(run.epochs) };
        if f.live.is_some() && step >= total {
            run.status = RunStatus::Completed;
        }
        if run.status == RunStatus::Running {
            run.eta_s = Some((total - step) as f64 * STEP_DT + (run.epochs - run.epoch) as f64 * 0.4);
        }
        run.best = (1..=(step / run.steps_per_epoch) as u32)
            .map(|e| (e, f.curve.epoch(e).val.map50_95))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(epoch, map50_95)| BestEpoch { epoch, map50_95 });
        run
    }

    fn sim_now(&self) -> i64 {
        if self.frozen { MOCK_NOW } else { MOCK_NOW + self.started.elapsed().as_secs() as i64 }
    }

    fn val_images(&self, dataset_id: &str) -> Vec<(u32, &ImageInfo)> {
        let Ok(f) = self.fixture(dataset_id) else { return Vec::new() };
        f.images
            .iter()
            .enumerate()
            .filter(|(_, im)| im.split == Split::Val && !im.boxes.is_empty())
            .map(|(i, im)| (i as u32, im))
            .collect()
    }
}

#[cfg(test)]
impl MockBackend {
    fn dataset_mut(&mut self, id: &str) -> &mut DatasetFixture {
        self.datasets.iter_mut().find(|d| d.ds.id == id).expect("a demo dataset")
    }
    pub fn with_data_dir(mut self, dir: &str) -> Self {
        self.faults.data_dir = Some(dir.into());
        self
    }
    pub fn with_more_val_images(mut self, id: &str, n: usize) -> Self {
        let f = self.dataset_mut(id);
        let (last, start) = (f.images.last().cloned().expect("an image"), f.images.len());
        f.images.extend((0..n).map(|i| ImageInfo {
            id: format!("img_{}", start + i + 1),
            split: Split::Val,
            ..last.clone()
        }));
        f.ds.splits.val += n as u64;
        self
    }
    pub fn with_paged_splits(mut self, id: &str, train: usize, val: usize) -> Self {
        let f = self.dataset_mut(id);
        let tpl = f.images.first().cloned().expect("an image");
        f.images = [(Split::Train, "train", 0, train), (Split::Val, "val", train, val)]
            .into_iter()
            .flat_map(|(split, dir, base, count)| {
                let tpl = tpl.clone();
                (0..count).map(move |i| ImageInfo {
                    id: format!("img_{}", base + i + 1),
                    file: format!("images/{dir}/{:05}.jpg", i + 1),
                    split,
                    ..tpl.clone()
                })
            })
            .collect();
        f.ds.splits = Splits { train: train as u64, val: val as u64, test: 0 };
        self
    }
    pub fn with_background_first(mut self, id: &str, n: usize) -> Self {
        self.dataset_mut(id).images.iter_mut().take(n).for_each(|im| im.boxes.clear());
        self
    }
    pub fn with_no_training_images(mut self, id: &str) -> Self {
        self.dataset_mut(id).ds.splits.train = 0;
        self
    }
    pub fn fail_metrics_once(&self) {
        self.faults.fail_metrics.store(true, Ordering::SeqCst);
    }
    pub fn fail_events_once(&self) {
        self.faults.fail_events.store(true, Ordering::SeqCst);
    }
    pub fn fail_instances_once(&self) {
        self.faults.fail_instances.store(true, Ordering::SeqCst);
    }
    pub fn fail_images_once_from(&self, offset: u32) {
        self.fail_images_from_with(offset, unreachable_err(), true);
    }
    pub fn fail_images_from_with(&self, offset: u32, error: ApiError, once: bool) {
        *self.faults.fail_images_from.lock().unwrap() = Some((offset, error, once));
    }
    pub fn clear_fail_images(&self) {
        *self.faults.fail_images_from.lock().unwrap() = None;
    }
    pub fn image_lists(&self) -> Vec<(String, ImageQuery)> {
        self.faults.image_lists.lock().unwrap().clone()
    }
    pub fn system_calls(&self) -> usize {
        self.faults.system_calls.load(Ordering::SeqCst)
    }
    pub fn fail_pixels(&self, on: bool) {
        self.faults.fail_pixels.store(on, Ordering::SeqCst);
    }
    pub fn break_dataset(&self, id: &str, code: &str, message: &str) {
        self.faults.broken.lock().unwrap().insert(id.into(), (code.into(), message.into()));
    }
    pub fn mend_dataset(&self, id: &str) {
        self.faults.broken.lock().unwrap().remove(id);
    }
    pub fn set_dataset_revision(&self, id: &str, rev: Option<&str>) {
        let mut map = self.faults.revisions.lock().unwrap();
        if let Some(r) = rev {
            map.insert(id.into(), r.into());
        } else {
            map.remove(id);
        }
    }
    pub fn restore(&self, id: &str) {
        self.faults.removed.lock().unwrap().remove(id);
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::cloud::{COLLECT_S, CloudSim, RELEASE_S, RTX4090_OFFER, RUNPOD_CONNECTION, cloud_providers};
    use super::training::resolve;
    use super::*;

    fn edit_sim<R>(m: &MockBackend, id: &str, f: impl FnOnce(&mut CloudSim) -> R) -> R {
        let mut runs = m.runs.lock().unwrap();
        f(runs.iter_mut().find(|r| r.run.id == id).and_then(|r| r.cloud.as_mut()).unwrap())
    }

    fn log_lines(m: &MockBackend, id: &str) -> Vec<String> {
        m.logs(id).unwrap().lines.into_iter().map(|l| l.message).collect()
    }

    fn cloud_cfg(offer: &str, max_hours: f32) -> TrainConfig {
        let mut c = MockBackend::new(0, true).run("run_7d1e").unwrap().config;
        (c.name, c.device) = ("cloudy".into(), "auto".into());
        c.compute = Some(Compute {
            connection_id: RUNPOD_CONNECTION.into(),
            offer_id: offer.into(),
            max_hours,
            disk_gb: None,
        });
        c
    }

    fn new_cloud_run(m: &MockBackend) -> Run {
        m.create_run(cloud_cfg(RTX4090_OFFER, 12.)).unwrap()
    }

    fn drain_until_stopped(rx: &Subscription) -> (Vec<u64>, bool) {
        let (mut steps, mut saw_ckpt) = (Vec::new(), false);
        loop {
            match rx.recv_timeout(Duration::from_secs(5)).expect("stream ends with a status") {
                RunEvent::Step(s) => steps.push(s.step),
                RunEvent::Log(l) => saw_ckpt |= l.message.contains("checkpoint"),
                RunEvent::Status(s) if s.status == RunStatus::Stopped => return (steps, saw_ckpt),
                _ => {}
            }
        }
    }

    #[test]
    fn resolves_as_the_trainer_does() {
        let base = MockBackend::new(0, true).run("run_7d1e").unwrap().config;
        let cfg = |batch, epochs| TrainConfig {
            name: "r".into(),
            dataset_id: "ds".into(),
            arch: Arch::N,
            epochs,
            batch,
            imgsz: 640,
            device: "auto".into(),
            optimizer: Optimizer::Auto,
            lr0: 0.01,
            ..base.clone()
        };
        let v1 = crate::arch::ModelArch::v1(Arch::N);
        for (epochs, expected) in [(30, 39), (10, 39), (1, 0)] {
            assert_eq!(resolve(&cfg(16, epochs), v1, 800, 3).warmup_iters, expected);
        }
        let s = resolve(&cfg(16, 100), v1, 3200, 3);
        assert_eq!(
            (s.optimizer, s.lr0, s.momentum, s.warmup_bias_lr, s.betas),
            (ResolvedOptimizer::Musgd, 0.01, 0.937, 0.1, None)
        );
        assert_eq!(resolve(&cfg(32, 527), v1, 1200, 3).optimizer, ResolvedOptimizer::Musgd);
    }

    #[test]
    fn frozen_mock_is_deterministic() {
        let (a, b) = (MockBackend::new(4200, true), MockBackend::new(4200, true));
        assert_eq!(a.runs().unwrap(), b.runs().unwrap());
        assert_eq!(a.metrics(LIVE_ID).unwrap(), b.metrics(LIVE_ID).unwrap());
        let live = a.run(LIVE_ID).unwrap();
        assert_eq!((live.status, live.epoch), (RunStatus::Running, 42));
        assert_eq!(a.metrics(LIVE_ID).unwrap().epochs.len(), 42);
    }

    #[test]
    fn every_epoch_and_eval_says_its_operating_point_and_source() {
        let m = MockBackend::new(4200, true);
        for r in m.runs().unwrap() {
            for e in m.metrics(&r.id).unwrap().epochs {
                let c = e.val.best_f1_conf.unwrap_or_else(|| panic!("{} ep {}", r.id, e.epoch));
                assert!((0.001..1.0).contains(&c) && (c * 1000.0 - (c * 1000.0).round()).abs() < 1e-3, "{c}");
            }
        }
        for model in m.models().unwrap() {
            let ev = m.model_eval(&model.id).unwrap();
            assert_eq!(ev.best_f1_conf, model.metrics.unwrap().best_f1_conf, "{}", model.id);
            assert!(ev.best_f1_conf.is_some(), "{}", model.id);
            let run = m.run(model.run_id.as_deref().unwrap()).unwrap();
            if let Some(best) = run.best {
                let best_ep =
                    m.metrics(&run.id).unwrap().epochs.into_iter().find(|e| e.epoch == best.epoch).unwrap();
                assert_eq!(ev.best_f1_conf, best_ep.val.best_f1_conf, "{}", model.id);
            }
            let ds = m.fixture(&run.config.dataset_id).unwrap();
            assert_eq!(
                (ev.dataset_id.as_deref(), ev.dataset_name.as_deref()),
                (Some(&*run.config.dataset_id), Some(&*ds.ds.name))
            );
            assert_eq!(
                (ev.split, ev.split_fallback.as_ref(), ev.images as u64),
                (Some(Split::Val), None, ds.ds.splits.val)
            );
            assert_eq!((ev.confusion_conf, ev.confusion_iou), (Some(0.25), Some(0.45)));
        }
    }

    #[test]
    fn learning_curves_improve() {
        let metrics = MockBackend::new(0, true).metrics("run_7d1e").unwrap();
        let (first, last) = (&metrics.epochs[0], metrics.epochs.last().unwrap());
        assert!(
            last.val.map50_95 > first.val.map50_95 + 0.3 && last.train_loss.total < first.train_loss.total
        );
        assert!(metrics.epochs.iter().all(|e| e.val.map50 >= e.val.map50_95));
    }

    #[test]
    fn image_pages_and_filters() {
        let m = MockBackend::new(0, true);
        let q = |split, class, limit| ImageQuery { split, class, limit, offset: 0 };
        let all = m.images("ds_8f2c", &q(None, None, 10)).unwrap();
        assert_eq!((all.total, all.images.len()), (1000, 10));
        assert_eq!(m.images("ds_8f2c", &q(Some(Split::Val), None, 500)).unwrap().total, 200);
        assert!(
            m.images("ds_8f2c", &q(None, Some(1), 5))
                .unwrap()
                .images
                .iter()
                .all(|im| im.boxes.iter().any(|b| b.class == 1))
        );
        match m.image("ds_8f2c", "img_00003", Some(128)).unwrap() {
            ImageData::Rgba { width, height, pixels } => {
                assert_eq!((width, height, pixels.len()), (128, 128, 128 * 128 * 4))
            }
            ImageData::Encoded(_) => panic!("mock returns raw pixels"),
        }
        assert!(m.image("ds_8f2c", "img_99999", None).is_err());
    }

    #[test]
    fn stats_match_images() {
        let ds = MockBackend::new(0, true).dataset("ds_3b91").unwrap();
        let stats = ds.stats.unwrap();
        assert_eq!(stats.class_counts.iter().sum::<u64>(), stats.boxes);
        assert_eq!(stats.boxes_per_image_hist.counts.iter().sum::<u64>(), ds.splits.total());
    }

    #[test]
    fn stop_and_errors() {
        let m = MockBackend::new(4200, true);
        assert_eq!(m.stop_run(LIVE_ID).unwrap().status, RunStatus::Stopped);
        assert!(m.stop_run(LIVE_ID).is_err());
        assert!(MockBackend::new(0, true).failing().runs().is_err());
        assert!(MockBackend::new(0, true).empty().datasets().unwrap().is_empty());
    }

    #[test]
    fn stopping_flushes_the_stream() {
        let m = MockBackend::new(500, false);
        let rx = m.events(LIVE_ID).unwrap();
        let mut last_step = 0;
        while last_step == 0 {
            if let RunEvent::Step(s) = rx.recv_timeout(Duration::from_secs(5)).expect("a live step") {
                last_step = s.step;
            }
        }
        let stopped = m.stop_run(LIVE_ID).unwrap();
        let (steps, saw_log) = drain_until_stopped(&rx);
        assert_eq!(steps.last().copied().unwrap_or(last_step), stopped.step);
        assert!(saw_log);
    }

    #[test]
    fn no_close_mosaic_still_learns() {
        let mut c = MockBackend::new(0, true).runs.lock().unwrap()[0].curve.clone();
        c.close_mosaic = 0;
        let (early, late) = (c.quality(1), c.quality(c.epochs));
        assert!(early.is_finite() && late.is_finite() && late > early + 0.3, "{early} -> {late}");
    }

    #[test]
    fn immediate_stop_flushes_exactly_to_the_stop_point() {
        let m = MockBackend::new(500, false);
        let rx = m.events(LIVE_ID).unwrap();
        let stopped = m.stop_run(LIVE_ID).unwrap();
        let (steps, _) = drain_until_stopped(&rx);
        assert!(steps.iter().all(|&s| s <= stopped.step) && steps.windows(2).all(|w| w[1] == w[0] + 1));
        if let Some(&last) = steps.last() {
            assert_eq!(last, stopped.step);
        }
    }

    #[test]
    fn the_demo_lists_the_real_providers() {
        let real: Vec<CloudProvider> = folo_cloud::providers().iter().map(|p| p.info()).collect();
        assert_eq!(cloud_providers(), real);
    }

    #[test]
    fn the_default_demo_has_one_released_cloud_run() {
        let m = MockBackend::new(0, true);
        let runs = m.runs().unwrap();
        let ids: Vec<&str> = runs.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(
            ids,
            [
                "run_a19f", "run_b7e2", "run_52e8", "run_e4f0", "run_1a2b", "run_7d1e", "run_c9f1",
                "run_d204", "run_0b5e"
            ]
        );
        assert_eq!(
            (
                runs.iter().filter(|r| r.status.is_active()).count(),
                runs.iter().filter(|r| r.cloud.is_some()).count()
            ),
            (2, 1)
        );
        let rel = m.run("run_c9f1").unwrap();
        let c = rel.cloud.as_ref().unwrap();
        assert_eq!((rel.status, c.phase), (RunStatus::Completed, CloudPhase::Released));
        assert!(rel.model_id.is_some() && rel.device.contains("A100"));
        let ts = |t: &Option<String>| t.as_deref().and_then(time::parse).unwrap();
        assert_eq!(ts(&rel.finished) - ts(&rel.started), 561);
        assert!((0.5..0.6).contains(&c.cost_usd.unwrap()), "{:?}", c.cost_usd);
        let inst = m.cloud_instances().unwrap();
        assert_eq!(
            (inst.len(), inst[0].status, inst[0].run_id.as_deref()),
            (1, CloudInstanceStatus::Terminated, Some("run_c9f1"))
        );
        assert_eq!(m.cloud_connections().unwrap().len(), 1);
        assert!(m.system().unwrap().features.iter().any(|f| f == folo_api::FEATURE_CLOUD));
        let log = log_lines(&m, "run_c9f1");
        let at = |s: &str| log.iter().position(|l| l.contains(s)).unwrap_or_else(|| panic!("{s}: {log:#?}"));
        let last = log.iter().rposition(|l| l.starts_with("epoch ")).unwrap();
        assert!(log[last].starts_with(&format!("epoch {}/", rel.epochs)));
        assert!(
            at("training on the instance") < at("copying its weights") && last < at("copying its weights")
        );
        assert!(at("copying its weights") < at("terminating the instance"));
        let again = log_lines(&m, "run_c9f1");
        for end in ["copying its weights", "terminating the instance"] {
            assert_eq!(again.iter().filter(|l| l.contains(end)).count(), 1, "{end}");
        }
    }

    #[test]
    fn a_cloud_runs_end_lines_follow_its_instance() {
        for (remote, read_first) in [(true, false), (false, false), (false, true)] {
            let m = MockBackend::new(0, true);
            let run = new_cloud_run(&m);
            let instance = edit_sim(&m, &run.id, |s| {
                (s.pre, s.anchor) = ([0.; 3], (0., s.total));
                s.t0 -= if remote { COLLECT_S + 1. } else { COLLECT_S / 2. };
                if remote {
                    s.base.instance_id = None;
                }
                s.base.instance_id.clone()
            });
            if read_first {
                log_lines(&m, &run.id);
            }
            if let Some(id) = &instance {
                m.terminate_instance(id).unwrap();
            }
            let lines = log_lines(&m, &run.id);
            let at = |s: &str| lines.iter().position(|l| l.contains(s));
            assert!(at("copying its weights").is_some() && at("terminating the instance").is_none());
            if !remote {
                assert!(at("copying its weights") < at("terminated by hand"));
            }
        }
    }

    #[test]
    fn terminating_a_stopped_runs_instance_keeps_its_stop() {
        let m = MockBackend::new(0, true);
        let run = new_cloud_run(&m);
        let (instance, stop) = edit_sim(&m, &run.id, |s| {
            (s.pre, s.t0) = ([0.; 3], s.t0 - 30.);
            let stop = s.elapsed();
            (s.ended, s.t0) = (Some((stop, Ended::Stopped)), s.t0 - 0.5);
            (s.base.instance_id.clone().unwrap(), stop)
        });
        m.terminate_instance(&instance).unwrap();
        assert_eq!(edit_sim(&m, &run.id, |s| s.ended), Some((stop, Ended::InstanceLost)));
        let i = m.cloud_instances().unwrap().into_iter().find(|i| i.id == instance).unwrap();
        assert_eq!(
            (i.status, i.ended),
            (CloudInstanceStatus::Terminated, Some(edit_sim(&m, &run.id, |s| s.at(stop + 0.5))))
        );
    }

    #[test]
    fn a_cloud_runs_log_read_as_it_ends_shows_each_line_once() {
        use crate::store::{Load, Store};
        let m = MockBackend::new(0, false);
        let run = new_cloud_run(&m);
        let spe = run.steps_per_epoch;
        edit_sim(&m, &run.id, |s| (s.pre, s.anchor) = ([0.; 3], (s.elapsed(), s.total - spe)));
        let rx = m.events(&run.id).unwrap();
        edit_sim(&m, &run.id, |s| s.t0 -= spe as f64 * s.step_dt + COLLECT_S + RELEASE_S + 1.);
        let mut store = Store::new(Arc::new(MockBackend::new(0, true)));
        store.logs.insert(run.id.clone(), Load::Loading);
        let history = m.logs(&run.id);
        while let Ok(ev) = rx.try_recv() {
            store.apply(&run.id, ev);
        }
        store.install_logs(&run.id, history);
        loop {
            match rx.recv_timeout(Duration::from_secs(60)) {
                Ok(ev) => store.apply(&run.id, ev),
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                Err(e) => panic!("the stream did not end: {e}"),
            }
        }
        let log: Vec<&str> =
            store.logs[&run.id].ready().unwrap().lines.iter().map(|l| l.message.as_str()).collect();
        let at = |s: &str| {
            let found: Vec<usize> = (0..log.len()).filter(|&i| log[i].contains(s)).collect();
            assert_eq!(found.len(), 1, "{s}: {log:#?}");
            found[0]
        };
        assert!(at(&format!("epoch {}/", run.epochs)) < at("copying its weights"));
        assert!(at("copying its weights") < at("terminating the instance"));
    }

    #[test]
    fn cloud_runs_upload_and_train() {
        let m = MockBackend::with_cloud_runs(0, true);
        let s = m.run("run_c1d0").unwrap();
        let sc = s.cloud.as_ref().unwrap();
        let p = sc.progress.unwrap();
        assert_eq!((s.status, sc.phase, s.queue_position), (RunStatus::Queued, CloudPhase::Syncing, None));
        assert!(
            (0.2..0.3).contains(&(p.done_bytes as f64 / p.total_bytes as f64))
                && s.device.is_empty()
                && s.started.is_none()
        );
        let t = m.run("run_c2e1").unwrap();
        let tc = t.cloud.as_ref().unwrap();
        assert_eq!((t.status, tc.phase, t.step), (RunStatus::Running, CloudPhase::Training, 4400));
        assert!(
            (tc.cost_usd.unwrap() - 0.69 * 2.4).abs() < 0.01
                && t.device.contains("RTX 4090")
                && tc.deadline.is_some()
                && tc.synced.is_some()
        );
        let inst = m.cloud_instances().unwrap();
        assert_eq!(inst.iter().map(|i| i.status.is_alive()).collect::<Vec<_>>(), [true, true, false]);
        assert_eq!(inst[2].status, CloudInstanceStatus::Terminated);
        let e = m.estimate_run(&cloud_cfg(RTX4090_OFFER, 12.)).unwrap();
        let cost = e.cost.unwrap();
        assert_eq!((e.device.as_str(), e.source), ("cloud", ThroughputSource::Reference));
        assert!(
            (cost.max_usd - 8.28).abs() < 1e-9
                && cost.est_usd_low < cost.est_usd
                && cost.est_usd < cost.est_usd_high
        );
        assert!(m.estimate_run(&m.run("run_7d1e").unwrap().config).unwrap().cost.is_none());
    }

    #[test]
    fn cloud_requests_are_checked_as_the_server_checks_them() {
        let m = MockBackend::new(0, true);
        let mut on_gpu = cloud_cfg(RTX4090_OFFER, 12.);
        on_gpu.device = "gpu:0".into();
        for (cfg, code, substr) in [
            (cloud_cfg("NVIDIA GeForce RTX 4090@community", 12.), "cloud_refused", ""),
            (cloud_cfg(RTX4090_OFFER, 1000.), "invalid_config", "max_hours"),
            (on_gpu, "invalid_config", ""),
            (cloud_cfg("nope", 12.), "offer_not_found", ""),
        ] {
            let e = m.create_run(cfg).unwrap_err();
            assert!(e.code == code && e.message.contains(substr), "{e:?}");
        }
        let run = new_cloud_run(&m);
        assert_eq!(
            (run.status, run.cloud.map(|c| c.phase)),
            (RunStatus::Queued, Some(CloudPhase::Provisioning))
        );
        let req = |key: &str| ConnectCloud {
            provider: "runpod".into(),
            name: String::new(),
            values: [("api_key".into(), key.into())].into(),
        };
        assert_eq!(m.connect_cloud(&req("rpa_bad_9")).unwrap_err().code, "cloud_auth_failed");
        let missing = m.connect_cloud(&req("")).unwrap_err();
        assert!(missing.code == "invalid_body" && missing.message.contains("API key"));
        let c = m.connect_cloud(&req("rpa_SECRETa1b2")).unwrap();
        assert_eq!((c.name.as_str(), c.values["api_key"].as_str()), ("RunPod 2", "••••a1b2"));
        assert!(!format!("{c:?}").contains("SECRET"));
        assert_eq!(m.disconnect_cloud(RUNPOD_CONNECTION).unwrap_err().code, "connection_in_use");
        m.disconnect_cloud(&c.id).unwrap();
        assert_eq!(m.check_cloud(&c.id).unwrap_err().code, "connection_not_found");
    }

    #[test]
    fn terminating_an_instance_fails_its_run() {
        let m = MockBackend::with_cloud_runs(0, true);
        let id = m.run("run_c2e1").unwrap().cloud.unwrap().instance_id.unwrap();
        assert_eq!(m.terminate_instance(&id).unwrap().status, CloudInstanceStatus::Terminated);
        let run = m.run("run_c2e1").unwrap();
        assert_eq!((run.status, run.error_code.as_deref()), (RunStatus::Failed, Some("cloud_instance_lost")));
        assert_eq!(m.terminate_instance("ci_nope").unwrap_err().code, "instance_not_found");
    }

    #[test]
    fn cloud_variants() {
        let none = MockBackend::with_cloud_runs(0, true).without_cloud();
        assert!(none.cloud_connections().unwrap().is_empty() && none.cloud_instances().unwrap().is_empty());
        let runs = none.runs().unwrap();
        assert!(runs.iter().all(|r| r.cloud.is_none() && r.config.compute.is_none()));
        assert_eq!(runs.len(), MockBackend::new(0, true).runs().unwrap().len());
        let trouble = MockBackend::with_cloud_runs(0, true).cloud_trouble();
        let conn = &trouble.cloud_connections().unwrap()[0];
        assert!(conn.status == CloudConnectionStatus::Error && conn.error.is_some());
        assert_eq!(trouble.cloud_offers(&conn.id, false).unwrap_err().code, "cloud_auth_failed");
        let stuck = trouble.cloud_instances().unwrap().into_iter().find(|i| i.error.is_some()).unwrap();
        assert_eq!(stuck.status, CloudInstanceStatus::Terminating);
        let run = trouble.run(stuck.run_id.as_deref().unwrap()).unwrap();
        assert_eq!((run.status, run.cloud.unwrap().phase), (RunStatus::Stopped, CloudPhase::Released));
    }

    #[test]
    fn a_cloud_run_streams_its_phases() {
        let m = MockBackend::new(0, false);
        let mut config = cloud_cfg(RTX4090_OFFER, 12.);
        config.epochs = 1;
        let run = m.create_run(config).unwrap();
        edit_sim(&m, &run.id, |s| s.pre = [1e6, 0., 1e6]);
        let rx = m.events(&run.id).unwrap();
        edit_sim(&m, &run.id, |s| (s.pre, s.anchor) = ([0., 0., 1e6], (s.train_at(), 0)));
        let (mut phases, mut statuses, mut uploads) = (Vec::new(), Vec::new(), 0);
        while let Ok(ev) = rx.recv_timeout(Duration::from_secs(5)) {
            match ev {
                RunEvent::Cloud(c) => {
                    uploads += usize::from(c.phase == CloudPhase::Syncing && c.progress.is_some());
                    if phases.last() != Some(&c.phase) {
                        phases.push(c.phase);
                        match c.phase {
                            CloudPhase::Syncing => edit_sim(&m, &run.id, |s| {
                                (s.pre[2], s.step_dt) = (s.elapsed(), 1e6);
                                s.anchor = (s.train_at(), 0);
                            }),
                            CloudPhase::Training => edit_sim(&m, &run.id, |s| {
                                (s.step_dt, s.anchor, s.t0) =
                                    (1e-6, (s.elapsed(), 0), s.t0 - COLLECT_S - RELEASE_S - 1.);
                            }),
                            _ => {}
                        }
                    }
                }
                RunEvent::Status(s) => statuses.push(s.status),
                _ => {}
            }
        }
        assert!(phases.windows(2).all(|w| w[0] < w[1]), "{phases:?}");
        assert!(
            phases.contains(&CloudPhase::Training)
                && phases.last() == Some(&CloudPhase::Released)
                && uploads > 0
        );
        assert_eq!(
            (statuses.first(), statuses.last()),
            (Some(&RunStatus::Queued), Some(&RunStatus::Completed))
        );
        assert!(statuses.contains(&RunStatus::Running));
    }

    #[test]
    fn predictions_respect_threshold() {
        let req = PredictRequest {
            model_id: "m_31aa".into(),
            input: PredictInput::Dataset { dataset_id: "ds_8f2c".into(), image_id: "img_00810".into() },
            conf: 0.5,
            iou: 0.7,
            max_det: 300,
            per_class_conf: None,
            conf_inclusive: false,
        };
        let p = MockBackend::new(0, true).predict(&req).unwrap();
        assert!(p.boxes.iter().all(|b| b.score >= 0.5) && p.timing.total_ms > p.timing.inference_ms);
    }
}
