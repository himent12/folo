//! In-process fixtures behind [`Backend`]: synthetic datasets, models, runs, live training, and cloud sims.

mod backend;
mod cloud;
mod presets;
mod rl;
#[cfg(test)]
mod tests;
mod training;
mod world;

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use crate::arch::ModelArch;
use crate::synth::{Scene, hash};

use super::time;
use super::*;
use cloud::{
    A100_OFFER, COLLECT_S, CloudSim, Ended, L40S_OFFER, RELEASE_S, RTX4090_OFFER, RUNPOD_CONNECTION,
    launch_state, runpod_connection, runpod_offers,
};
use training::{Clock, Curve, RunFixture, initial_logs, mock_measured, resolve};

/// Demo model menus and defaults shared by Agent Labeling and RL.
pub(super) enum AgentCatalog {
    Labeling,
    Rl,
}

impl AgentCatalog {
    pub(super) fn agents(self) -> Vec<LabelAgent> {
        use {LabelAgentId as Id, LabelEffort as Eff};
        let claude_m = &[("sonnet", "Sonnet", false), ("haiku", "Haiku", false), ("opus", "Opus", false)][..];
        let codex_m = &[("o3", "o3", true), ("codex-mini", "codex-mini", true)][..];
        let agy_m = &[
            ("gemini-4-neon", "Gemini 4 Neon", false),
            ("gemini-4-hydrogen", "Gemini 4 Hydrogen", false),
            ("gemini-4-carbon", "Gemini 4 Carbon", false),
            ("gemini-4-argon", "Gemini 4 Argon", false),
        ][..];
        let (default, effort, flash) = match self {
            Self::Labeling => (None, Eff::Low, Some(("gemini-3.8-flash", "Gemini 3.8 Flash", false))),
            Self::Rl => (Some("gemini-4-neon"), Eff::High, None),
        };
        [
            (Id::Claude, "Claude Code", "2.1.30", claude_m, Some("sonnet"), Eff::Medium, false),
            (Id::Codex, "Codex", "0.42.0", codex_m, Some("o3"), Eff::Medium, true),
            (Id::Antigravity, "Antigravity", "1.5.13", agy_m, default, effort, false),
        ]
        .into_iter()
        .map(|(id, name, ver, list, def, default_effort, fast)| LabelAgent {
            id,
            name: name.into(),
            available: true,
            version: Some(ver.into()),
            models: list
                .iter()
                .copied()
                .chain(flash.filter(|_| id == Id::Antigravity))
                .map(|(i, l, f)| LabelModel { id: i.into(), label: l.into(), fast: f })
                .collect(),
            default_model: def.map(Into::into),
            default_effort,
            fast,
            hint: None,
        })
        .collect()
    }
}

/// The fixtures' "now": 2026-11-08T07:30:00Z.
pub const MOCK_NOW: i64 = 1_794_123_000;
/// Seconds per training step of a live mock run.
const STEP_DT: f64 = 0.12;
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

type PixelCache = Mutex<HashMap<(String, String, u32), Arc<Vec<u8>>>>;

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

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Stage {
    Armed,
    Held,
    #[cfg_attr(not(test), allow(dead_code))]
    Released,
}

struct Gate {
    stage: Mutex<Stage>,
    moved: Condvar,
}

/// The test's hand on a held call ([`MockBackend::hold`]). Dropping it releases the call.
#[cfg(test)]
pub struct Held(Arc<Gate>);

#[cfg(test)]
impl Held {
    /// Blocks until the call was made and its answer is waiting.
    pub fn wait_held(&self) {
        let stage = self.0.stage.lock().unwrap();
        let (stage, timeout) = self
            .0
            .moved
            .wait_timeout_while(stage, std::time::Duration::from_secs(10), |s| *s == Stage::Armed)
            .unwrap();
        assert!(!timeout.timed_out() || *stage != Stage::Armed, "the held call was never made");
    }

    /// Whether the call's answer is still waiting.
    pub fn is_held(&self) -> bool {
        *self.0.stage.lock().unwrap() == Stage::Held
    }

    /// Lets the answer go.
    pub fn release(&self) {
        *self.0.stage.lock().unwrap() = Stage::Released;
        self.0.moved.notify_all();
    }
}

#[cfg(test)]
impl Drop for Held {
    fn drop(&mut self) {
        self.release();
    }
}

#[derive(Clone)]
pub(in crate::api) struct DatasetFixture {
    pub(in crate::api) ds: Dataset,
    pub(in crate::api) seed: u64,
    pub(in crate::api) max_objects: u32,
    pub(in crate::api) small: bool,
    pub(in crate::api) images: Vec<ImageInfo>,
}

fn hist_bin(edges: &[f64], value: f64) -> usize {
    edges.windows(2).position(|w| value >= w[0] && value < w[1]).unwrap_or(edges.len() - 2)
}

impl DatasetFixture {
    fn new(
        (id, name, path, format): (&str, &str, &str, &str),
        classes: &[&str],
        splits: (u32, u32, u32),
        (max_objects, small): (u32, bool),
        sizes: &'static [(u32, u32)],
        created: i64,
    ) -> Self {
        let seed = hash(id);
        let total = splits.0 + splits.1 + splits.2;
        let images: Vec<ImageInfo> = (0..total)
            .map(|i| {
                let split = if i < splits.0 {
                    Split::Train
                } else if i < splits.0 + splits.1 {
                    Split::Val
                } else {
                    Split::Test
                };
                let (w, h) = sizes[(i as usize * 7 + 3) % sizes.len()];
                let scene = Scene::generate(
                    seed ^ (i as u64).wrapping_mul(0x9E37),
                    classes.len() as u32,
                    max_objects,
                    small,
                );
                ImageInfo {
                    id: format!("img_{:05}", i + 1),
                    file: format!("images/{}/img_{:05}.jpg", split.label(), i + 1),
                    split,
                    width: w,
                    height: h,
                    boxes: scene.boxes(w, h),
                }
            })
            .collect();
        let mut class_counts = vec![0u64; classes.len()];
        let size_edges = vec![0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0];
        let mut size_counts = vec![0u64; size_edges.len() - 1];
        let per_edges = vec![0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0];
        let mut per_counts = vec![0u64; per_edges.len() - 1];
        let (mut boxes, mut empty) = (0u64, 0u64);
        for im in &images {
            boxes += im.boxes.len() as u64;
            empty += u64::from(im.boxes.is_empty());
            per_counts[hist_bin(&per_edges, im.boxes.len() as f64)] += 1;
            for b in &im.boxes {
                class_counts[b.class as usize] += 1;
                let area = (((b.x2 - b.x1) * (b.y2 - b.y1)) as f64 / (im.width * im.height) as f64).sqrt();
                size_counts[hist_bin(&size_edges, area)] += 1;
            }
        }
        let ds = Dataset {
            id: id.into(),
            name: name.into(),
            path: path.into(),
            format: if format == "coco" { DatasetFormat::Coco } else { DatasetFormat::Yolo },
            classes: classes.iter().map(|c| (*c).to_string()).collect(),
            created: time::format(created),
            splits: Splits { train: splits.0 as u64, val: splits.1 as u64, test: splits.2 as u64 },
            stats: Some(DatasetStats {
                boxes,
                empty_images: empty,
                broken_labels: if small { 3 } else { 0 },
                class_counts,
                box_size_hist: Histogram { edges: size_edges, counts: size_counts },
                boxes_per_image_hist: Histogram { edges: per_edges, counts: per_counts },
            }),
            revision: None,
        };
        Self { ds, seed, max_objects, small, images }
    }

    pub(super) fn scene(&self, index: u32) -> Scene {
        Scene::generate(
            self.seed ^ (index as u64).wrapping_mul(0x9E37),
            self.ds.classes.len() as u32,
            self.max_objects,
            self.small,
        )
    }
}

/// Fault injection, holds, and inspection state used by tests.
#[derive(Default)]
struct Faults {
    removed: Mutex<HashSet<String>>,
    holds: Mutex<Vec<(&'static str, Arc<Gate>)>>,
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
    worlds: Arc<world::MockWorlds>,
    rl: Arc<rl::MockRl>,
    faults: Faults,
    run_archs: Mutex<HashMap<String, String>>,
    model_archs: Mutex<HashMap<String, String>>,
    clock: Clock,
}

type RunRow = (&'static str, &'static str, usize, Arch, (u32, u32, u32), RunStatus, u64, u64, f64, f32, f32);

struct RunSpec {
    id: &'static str,
    config: TrainConfig,
    status: RunStatus,
    step: u64,
    spe: u64,
    hrs: f64,
    map_max: f32,
    ips: f32,
    model: Option<&'static str>,
    error: Option<&'static str>,
}

impl RunSpec {
    fn new(
        ds: &[DatasetFixture],
        (id, n, d, arch, (ep, b, sz), status, step, spe, hrs, map_max, ips): RunRow,
    ) -> Self {
        let config = TrainConfig {
            name: n.into(),
            dataset_id: ds[d].ds.id.clone(),
            arch,
            epochs: ep,
            batch: b,
            imgsz: sz,
            device: "gpu:0".into(),
            optimizer: Optimizer::Auto,
            lr0: 0.01,
            weights: None,
            augment: Augment::default(),
            seed: 0,
            amp: false,
            head: Default::default(),
            compute: None,
            cos_lr: None,
            patience: None,
            lrf: None,
            warmup_epochs: None,
        };
        Self { id, config, status, step, spe, hrs, map_max, ips, model: None, error: None }
    }
    fn model(mut self, id: &'static str) -> Self {
        self.model = Some(id);
        self
    }
    fn error(mut self, msg: &'static str) -> Self {
        self.error = Some(msg);
        self
    }
    fn cpu(mut self) -> Self {
        self.config.device = "cpu".into();
        self
    }
    fn o2o_amp(mut self) -> Self {
        (self.config.head, self.config.amp) = (Head::O2o, true);
        self
    }
    fn cloud(mut self, offer: &str, max_hours: f32) -> Self {
        self.config.device = "auto".into();
        self.config.compute = Some(Compute {
            connection_id: RUNPOD_CONNECTION.into(),
            offer_id: offer.into(),
            max_hours,
            disk_gb: None,
            swarm_size: 1,
        });
        self
    }
}

fn model_hw(id: &str, arch: Arch, sz: u32) -> (u64, f64, u64) {
    match (id, arch, sz) {
        ("m_7c12", _, _) => (1_980_992, 3.5, 4_000_000),
        ("m_31ab", _, _) => (2_630_000, 6.6, 2_700_000),
        (_, Arch::S, _) => (9_420_000, 21.5, 18_900_000),
        (_, _, 320) => (2_630_000, 1.7, 5_400_000),
        _ => (2_630_000, 6.6, 5_400_000),
    }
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
    #[cfg(test)]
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

    fn build(live_step: u32, frozen: bool, cloud_runs: bool) -> Self {
        const C3: &[&str] = &["circle", "square", "triangle"];
        const C5: &[&str] = &["circle", "square", "triangle", "star", "hexagon"];
        let h = |hours: f64| MOCK_NOW - (hours * 3600.0) as i64;
        let datasets: Vec<DatasetFixture> = [
            ("ds_8f2c", "shapes", "yolo", C3, (800, 200, 0), 6, false, &[(640, 640)][..], 70.0),
            (
                "ds_3b91",
                "shapes-hard",
                "coco",
                C5,
                (3200, 800, 400),
                12,
                true,
                &[(640, 480), (800, 600), (480, 640), (640, 640)],
                30.0,
            ),
            ("ds_c07a", "shapes-mini", "yolo", C3, (240, 60, 0), 4, false, &[(320, 320)], 4.0),
            (
                "ds_5e21",
                "shapes-crowded",
                "yolo",
                C5,
                (1600, 400, 200),
                24,
                false,
                &[(640, 640), (800, 600)],
                200.0,
            ),
            ("ds_a3d0", "shapes-tiny", "yolo", C3, (1200, 300, 0), 10, true, &[(512, 512)], 120.0),
        ]
        .into_iter()
        .map(|(id, n, fmt, cls, sp, mo, sm, sz, hrs)| {
            DatasetFixture::new((id, n, &format!("D:/data/{n}"), fmt), cls, sp, (mo, sm), sz, h(hrs))
        })
        .collect();

        use Arch as A;
        let mut models: Vec<Model> = [
            ("m_44c0", "shapes-hard-s-best", A::S, 640, 1, 6.5, "run_52e8", [0.874, 0.624, 0.861, 0.792]),
            ("m_31aa", "shapes-n-best", A::N, 640, 0, 52.0, "run_7d1e", [0.952, 0.781, 0.928, 0.903]),
            ("m_31ab", "shapes-n-f16", A::N, 640, 0, 51.5, "run_7d1e", [0.951, 0.780, 0.927, 0.903]),
            ("m_90d2", "shapes-mini-n-last", A::N, 320, 2, 3.2, "run_1a2b", [0.803, 0.544, 0.817, 0.716]),
            ("m_7c11", "shapes-crowded-s-best", A::S, 640, 3, 128., "run_c9f1", [0.801, 0.553, 0.790, 0.742]),
            ("m_7c12", "shapes-tiny-n-best", A::N, 512, 4, 98.0, "run_d204", [0.661, 0.402, 0.712, 0.584]),
        ]
        .into_iter()
        .map(|(id, name, arch, imgsz, ds, hrs, run, m)| {
            let (params, flops_g, bytes) = model_hw(id, arch, imgsz);
            let metrics = ModelMetrics {
                map50: m[0],
                map50_95: m[1],
                precision: m[2],
                recall: m[3],
                best_f1_conf: Some(((0.42 - 0.18 * m[1]) * 100.).round() / 100.),
            };
            Model {
                id: id.into(),
                name: name.into(),
                arch,
                imgsz,
                classes: datasets[ds].ds.classes.clone(),
                params,
                flops_g,
                bytes,
                created: time::format(h(hrs)),
                run_id: Some(run.into()),
                metrics: Some(metrics),
                head: Head::O2m,
                trained_with: None,
                precision: Some(folo_api::ModelPrecision::F32),
                fused: Some(false),
                source: Some(ModelSource::Run),
                about: None,
                path: None,
                v2: None,
            }
        })
        .collect();
        models[0].head = Head::O2o;
        models[0].trained_with = Some(folo_api::TrainedWith { amp: true, imgsz: 640, epochs: 120 });
        models[2].precision = Some(folo_api::ModelPrecision::F16);
        models[2].fused = Some(true);

        use RunStatus as S;
        let (run, q, done, fail, stop) = (S::Running, S::Queued, S::Completed, S::Failed, S::Stopped);
        let (r, ls) = (|row: RunRow| RunSpec::new(&datasets, row), live_step as u64);
        let oom = "GPU out of memory: tried to allocate 2.1 GiB with 0.6 GiB free (batch 64, imgsz 1024)";
        let mut specs = vec![
            r((LIVE_ID, "shapes-hard-m", 1, A::M, (100, 32, 640), run, ls, 100, 0.25, 0.71, 268.)),
            r(("run_b7e2", "shapes-mini-s", 2, A::S, (60, 16, 320), q, 0, 19, 0.1, 0.6, 900.)),
            r(("run_52e8", "shapes-hard-s", 1, A::S, (120, 32, 640), done, 12_000, 100, 9., 0.612, 412.))
                .o2o_amp()
                .model("m_44c0"),
            r(("run_e4f0", "shapes-hard-l", 1, A::L, (100, 64, 1024), fail, 112, 50, 10.5, 0.7, 96.))
                .error(oom),
            r(("run_1a2b", "shapes-mini-n", 2, A::N, (100, 16, 320), stop, 555, 15, 4., 0.58, 140.))
                .cpu()
                .model("m_90d2"),
            r(("run_7d1e", "shapes-n", 0, A::N, (100, 16, 640), done, 5000, 50, 55., 0.781, 610.))
                .model("m_31aa"),
            r(("run_c9f1", "shapes-crowded-s", 3, A::S, (80, 32, 640), done, 4000, 50, 131., 0.553, 398.))
                .cloud(A100_OFFER, 12.)
                .model("m_7c11"),
            r(("run_d204", "shapes-tiny-n", 4, A::N, (60, 32, 512), done, 2280, 38, 101., 0.402, 720.))
                .model("m_7c12"),
            r(("run_0b5e", "shapes-crowded-m", 3, A::M, (120, 32, 800), stop, 1150, 50, 30., 0.6, 241.)),
        ];
        if cloud_runs {
            let c1 =
                r((CLOUD_SYNCING_ID, "shapes-crowded-l", 3, A::L, (120, 32, 800), q, 0, 50, 0.1, 0.62, 120.))
                    .cloud(L40S_OFFER, 24.);
            let c2 = r((
                CLOUD_TRAINING_ID,
                "shapes-hard-l-2",
                1,
                A::L,
                (100, 32, 1024),
                run,
                4400,
                100,
                2.4,
                0.7,
                96.,
            ))
            .cloud(RTX4090_OFFER, 12.);
            specs.splice(2..2, [c1, c2]);
        }

        let (now, offers, gib) = (Instant::now(), runpod_offers(), 1u64 << 30);
        let clock = Clock { frozen, started: now };
        let runs: Vec<RunFixture> = specs
            .into_iter()
            .map(|s| {
                let run_arch = if s.id == "run_d204" {
                    ModelArch::v2(s.config.arch)
                } else {
                    ModelArch::v1(s.config.arch)
                };
                let ds = datasets.iter().find(|d| d.ds.id == s.config.dataset_id);
                let nc = ds.map_or(5, |d| d.ds.classes.len());
                let resolved = resolve(&s.config, run_arch, s.spe * s.config.batch as u64, nc);
                let curve = Curve::new(
                    hash(s.id),
                    &s.config,
                    s.spe,
                    resolved.lr0 as f32,
                    s.map_max,
                    s.ips,
                    ds.map_or(3, |d| d.ds.classes.len() as u32),
                );
                let (created, total) = (h(s.hrs), s.config.epochs as u64 * s.spe);
                let run_secs = (s.step as f64 * (s.config.batch as f64 / s.ips as f64)) as i64;
                let rds = ds.map(|d| RunDataset { name: d.ds.name.clone(), classes: d.ds.classes.clone() });
                let mut f = RunFixture::new(
                    s.id.into(),
                    s.config,
                    s.status,
                    time::format(created),
                    s.spe,
                    curve,
                    rds,
                );
                f.step = s.step.min(total);
                f.run.step = s.step;
                f.run.started = (s.status != S::Queued).then(|| time::format(created + 5));
                f.run.finished = matches!(s.status, S::Completed | S::Stopped | S::Failed)
                    .then(|| time::format(created + 5 + run_secs + s.step as i64 / s.spe as i64 * 3));
                f.run.model_id = s.model.map(Into::into);
                f.run.error = s.error.map(Into::into);
                f.run.error_code = s.error.map(|_| "training_failed".into());
                f.run.resolved = (s.status != S::Queued).then_some(resolved);
                if let Some(compute) = f.run.config.compute.clone()
                    && let Some(offer) = offers.iter().find(|o| o.id == compute.offer_id).cloned()
                {
                    let base = launch_state(&f.run.id, &compute, "runpod", offer, true);
                    let mut sim = CloudSim::new(base, clock, created as f64, total);
                    match f.run.id.as_str() {
                        CLOUD_SYNCING_ID => (sim.pre, sim.upload_bytes) = ([40., 150., 680.], gib * 24 / 5),
                        CLOUD_TRAINING_ID => {
                            (sim.pre, sim.upload_bytes) = ([45., 230., 290.], gib * 21 / 10);
                            sim.anchor = ((MOCK_NOW - created) as f64, f.step);
                        }
                        _ => {
                            let ts =
                                |t: &Option<String>| t.as_deref().and_then(time::parse).unwrap_or(created);
                            let trained =
                                (ts(&f.run.finished) - ts(&f.run.started)) as f64 - COLLECT_S - RELEASE_S;
                            (sim.pre, sim.upload_bytes) = ([45., 240., 360.], gib * 13 / 10);
                            sim.step_dt = trained / total as f64;
                        }
                    }
                    if sim.anchor.1 == 0 {
                        sim.anchor.0 = sim.train_at();
                    }
                    f.cloud = Some(sim);
                } else {
                    f.live = (s.status == S::Running && !frozen).then_some((s.step, now));
                    f.run.queue_position = (s.status == S::Queued).then_some(1);
                }
                f.logs = initial_logs(&f, run_arch, created);
                f
            })
            .collect();

        for model in &mut models {
            if let Some(f) = runs.iter().find(|f| Some(&*f.run.id) == model.run_id.as_deref())
                && let (Some(best), Some(metrics)) = (Self::snapshot(f).best, model.metrics.as_mut())
            {
                metrics.best_f1_conf = f.curve.epoch(best.epoch).val.best_f1_conf;
            }
        }
        let fixture_runs = runs.iter().map(|f| f.run.id.clone()).collect();
        Self {
            datasets,
            models,
            fixture_runs,
            measured: Mutex::new(mock_measured()),
            runs: Arc::new(Mutex::new(runs)),
            frozen,
            started: now,
            image_cache: Mutex::new(HashMap::new()),
            fail: false,
            empty: false,
            connections: Mutex::new(vec![runpod_connection()]),
            benches: Arc::new(crate::api::mock_bench::MockBench::new(frozen, now)),
            worlds: world::new_mock_worlds(),
            rl: rl::MockRl::new(frozen),
            faults: Faults::default(),
            run_archs: Mutex::new(HashMap::from([("run_d204".into(), "folo2-n".into())])),
            model_archs: Mutex::new(HashMap::from([("m_7c12".into(), "folo2-n".into())])),
            clock,
        }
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
                ModelArch::v1(f.run.config.arch),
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
            c.error = Some("RunPod rejected the API key (401 Unauthorized): it was revoked or lost write access to pods.".into());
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

    fn hold_point(&self, call: &str) {
        let gate = {
            let mut holds = self.faults.holds.lock().unwrap();
            let Some(at) = holds.iter().position(|(c, _)| *c == call) else { return };
            holds.remove(at).1
        };
        let mut stage = gate.stage.lock().unwrap();
        if *stage == Stage::Armed {
            *stage = Stage::Held;
            gate.moved.notify_all();
        }
        let _released = gate.moved.wait_while(stage, |s| *s == Stage::Held).unwrap();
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
    pub fn hold(&self, call: &'static str) -> Held {
        let gate = Arc::new(Gate { stage: Mutex::new(Stage::Armed), moved: Condvar::new() });
        self.faults.holds.lock().unwrap().push((call, gate.clone()));
        Held(gate)
    }
    fn dataset_mut(&mut self, id: &str) -> &mut DatasetFixture {
        self.datasets.iter_mut().find(|d| d.ds.id == id).expect("a demo dataset")
    }
    pub fn with_data_dir(mut self, dir: &str) -> Self {
        self.faults.data_dir = Some(dir.into());
        self
    }
    /// Simulate a new checkpoint under an existing model id.
    pub fn with_model_metrics(mut self, id: &str, metrics: ModelMetrics) -> Self {
        self.models.iter_mut().find(|m| m.id == id).unwrap().metrics = Some(metrics);
        self
    }
    /// Mutate a demo model fixture to simulate a replaced checkpoint under the same id.
    pub fn with_model_mut(mut self, id: &str, f: impl FnOnce(&mut Model)) -> Self {
        f(self.models.iter_mut().find(|m| m.id == id).unwrap());
        self
    }
    /// Override or clear the mock's canonical architecture for a model (and its linked run).
    pub fn with_model_arch(self, id: &str, arch: Option<&str>) -> Self {
        let run_id = self.models.iter().find(|m| m.id == id).and_then(|m| m.run_id.clone());
        let mut models = self.model_archs.lock().unwrap();
        let mut runs = self.run_archs.lock().unwrap();
        match arch {
            Some(a) => {
                models.insert(id.into(), a.into());
                if let Some(rid) = run_id {
                    runs.insert(rid, a.into());
                }
            }
            None => {
                models.remove(id);
                if let Some(rid) = run_id {
                    runs.remove(&rid);
                }
            }
        }
        drop((models, runs));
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
    #[rustfmt::skip]
    pub fn with_background_first(mut self, id: &str, n: usize) -> Self { self.dataset_mut(id).images.iter_mut().take(n).for_each(|im| im.boxes.clear()); self }
    #[rustfmt::skip]
    pub fn with_no_training_images(mut self, id: &str) -> Self { self.dataset_mut(id).ds.splits.train = 0; self }
    #[rustfmt::skip]
    pub fn fail_metrics_once(&self) { self.faults.fail_metrics.store(true, Ordering::SeqCst); }
    #[rustfmt::skip]
    pub fn fail_events_once(&self) { self.faults.fail_events.store(true, Ordering::SeqCst); }
    #[rustfmt::skip]
    pub fn fail_instances_once(&self) { self.faults.fail_instances.store(true, Ordering::SeqCst); }
    #[rustfmt::skip]
    pub fn fail_images_once_from(&self, offset: u32) { self.fail_images_from_with(offset, unreachable_err(), true); }
    #[rustfmt::skip]
    pub fn fail_images_from_with(&self, offset: u32, error: ApiError, once: bool) { *self.faults.fail_images_from.lock().unwrap() = Some((offset, error, once)); }
    #[rustfmt::skip]
    pub fn clear_fail_images(&self) { *self.faults.fail_images_from.lock().unwrap() = None; }
    #[rustfmt::skip]
    pub fn image_lists(&self) -> Vec<(String, ImageQuery)> { self.faults.image_lists.lock().unwrap().clone() }
    #[rustfmt::skip]
    pub fn system_calls(&self) -> usize { self.faults.system_calls.load(Ordering::SeqCst) }
    #[rustfmt::skip]
    pub fn fail_pixels(&self, on: bool) { self.faults.fail_pixels.store(on, Ordering::SeqCst); }
    #[rustfmt::skip]
    pub fn break_dataset(&self, id: &str, code: &str, message: &str) { self.faults.broken.lock().unwrap().insert(id.into(), (code.into(), message.into())); }
    #[rustfmt::skip]
    pub fn mend_dataset(&self, id: &str) { self.faults.broken.lock().unwrap().remove(id); }
    pub fn set_dataset_revision(&self, id: &str, rev: Option<&str>) {
        let mut map = self.faults.revisions.lock().unwrap();
        if let Some(r) = rev {
            map.insert(id.into(), r.into());
        } else {
            map.remove(id);
        }
    }
    #[rustfmt::skip]
    pub fn restore(&self, id: &str) { self.faults.removed.lock().unwrap().remove(id); }
}
