//! The demo's contents: datasets, models, and finished, failed, stopped, queued, live and cloud runs.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::api::time;
use crate::api::*;
use crate::arch::ModelArch;
use crate::synth::hash;

use super::cloud::{
    A100_OFFER, COLLECT_S, CloudSim, L40S_OFFER, RELEASE_S, RTX4090_OFFER, RUNPOD_CONNECTION, launch_state,
    runpod_connection, runpod_offers,
};
use super::datasets::DatasetFixture;
use super::throughput::mock_measured;
use super::training::{Clock, Curve, RunFixture, initial_logs, resolve};
use super::{CLOUD_SYNCING_ID, CLOUD_TRAINING_ID, Faults, LIVE_ID, MOCK_NOW, MockBackend};

const C3: &[&str] = &["circle", "square", "triangle"];
const C5: &[&str] = &["circle", "square", "triangle", "star", "hexagon"];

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
    pub(super) fn build(live_step: u32, frozen: bool, cloud_runs: bool) -> Self {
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
            let (cs, ct) = (CLOUD_SYNCING_ID, CLOUD_TRAINING_ID);
            let c1 = r((cs, "shapes-crowded-l", 3, A::L, (120, 32, 800), q, 0, 50, 0.1, 0.62, 120.))
                .cloud(L40S_OFFER, 24.);
            let c2 = r((ct, "shapes-hard-l-2", 1, A::L, (100, 32, 1024), run, 4400, 100, 2.4, 0.7, 96.))
                .cloud(RTX4090_OFFER, 12.);
            specs.splice(2..2, [c1, c2]);
        }

        let (now, offers, gib) = (Instant::now(), runpod_offers(), 1u64 << 30);
        let clock = Clock { frozen, started: now };
        let runs: Vec<RunFixture> = specs
            .into_iter()
            .map(|s| {
                let ds = datasets.iter().find(|d| d.ds.id == s.config.dataset_id);
                let nc = ds.map_or(5, |d| d.ds.classes.len());
                let resolved = resolve(&s.config, s.spe * s.config.batch as u64, nc);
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
                let run_arch = if f.run.id == "run_d204" {
                    ModelArch::v2(f.run.config.arch)
                } else {
                    ModelArch::v1(f.run.config.arch)
                };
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
            faults: Faults::default(),
            run_archs: Mutex::new(HashMap::from([("run_d204".into(), "folo2-n".into())])),
            model_archs: Mutex::new(HashMap::from([("m_7c12".into(), "folo2-n".into())])),
            clock,
        }
    }
}
