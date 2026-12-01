//! The seeded catalogue: three datasets, the finished runs and their models, and the live run.

use std::sync::{Arc, RwLock};

use folo_api::{Arch, Compute, Head, Model, ModelPrecision, ModelSource, RunStatus, Splits, TrainConfig};

use crate::util::{fnv1a, parse_rfc3339, rfc3339, unix_now};

use super::cloud::{self, CONNECTION, MockCloud, SEEDED_OFFER, SimCloud};
use super::datasets::{DatasetEntry, ProcDataset};
use super::models::{EvalBasis, StaticModel};
use super::runs::{Curve, LiveClock, SimRun, Timeline};
use super::scene::Theme;
use super::{
    CLOUD_RUN, DEVICE, MockStore, MockTensorCores, model_bytes, steps_per_epoch, throughput, weights,
};

enum End {
    Completed,
    Stopped(u64),
    Failed(u64, &'static str),
}

fn default_cfg() -> TrainConfig {
    serde_json::from_str(r#"{"dataset_id":""}"#).expect("defaults")
}

impl MockStore {
    /// Builds the mock catalogue. The live run starts at epoch ~12 so charts have data right away.
    pub fn new() -> MockStore {
        MockStore::with_cloud(MockCloud::from_env())
    }

    /// [`MockStore::new`] serving `cloud`.
    pub fn with_cloud(cloud: MockCloud) -> MockStore {
        use Arch::{L, M, N, S};
        use End::{Completed, Failed, Stopped};
        use Theme::{Fasteners, Shapes, Traffic};

        let ds = |id, name, theme, classes: &[&str], (w, h), (tr, va, te), seed, day, broken| {
            let classes = classes.iter().map(|s| (*s).to_string()).collect();
            let (splits, created) = (Splits { train: tr, val: va, test: te }, format!("2026-10-{day}:00Z"));
            Arc::new(DatasetEntry::Proc(ProcDataset::new(
                id, name, theme, classes, w, h, splits, seed, created, broken,
            )))
        };
        let datasets = vec![
            ds(
                "ds_5a1e",
                "shapes-1k",
                Shapes,
                &["circle", "square", "triangle"],
                (640, 640),
                (800, 200, 0),
                1,
                "12T09:14",
                0,
            ),
            ds(
                "ds_7c2f",
                "traffic-cams",
                Traffic,
                &["car", "truck", "bus", "person", "bicycle"],
                (1280, 720),
                (1900, 400, 100),
                2,
                "19T14:02",
                3,
            ),
            ds(
                "ds_3b9d",
                "fasteners",
                Fasteners,
                &["bolt", "nut"],
                (1920, 1080),
                (700, 160, 0),
                3,
                "27T20:41",
                0,
            ),
        ];

        let oom = "gpu:0 out of memory: tried to allocate 2.25 GiB (15.21 GiB of 15.99 GiB in use); \
                   lower --batch or --imgsz";
        let defs = [
            ("run_1a01", "shapes-n", 0, N, 100, 16, 0.78, "13T08:05", Completed, Some("m_31aa")),
            ("run_1a02", "shapes-s", 0, S, 100, 16, 0.84, "14T10:30", Completed, Some("m_31ab")),
            ("run_2b01", "traffic-s", 1, S, 120, 16, 0.52, "20T07:45", Completed, Some("m_42c1")),
            ("run_2b02", "traffic-m", 1, M, 150, 16, 0.60, "22T18:10", Stopped(10_384), Some("m_42c2")),
            ("run_2b03", "traffic-l", 1, L, 150, 32, 0.62, "24T09:00", Failed(137, oom), None),
            ("run_3c01", "fasteners-n", 2, N, 80, 16, 0.61, "28T11:20", Completed, Some("m_53d1")),
        ];
        let seeded_offer = cloud::offers().into_iter().find(|o| o.id == SEEDED_OFFER).expect("seeded offer");
        let (mut runs, mut models) = (Vec::new(), Vec::new());
        for (id, name, ds, arch, epochs, batch, quality, day, end, mid) in defs {
            let (entry, meta) = (&datasets[ds], datasets[ds].meta());
            let compute = (id == CLOUD_RUN && cloud != MockCloud::Off).then(|| Compute {
                connection_id: CONNECTION.into(),
                offer_id: SEEDED_OFFER.into(),
                max_hours: folo_api::DEFAULT_MAX_HOURS,
                disk_gb: None,
            });
            let (amp, head) = (id == CLOUD_RUN, if id == "run_1a02" { Head::O2o } else { Head::O2m });
            let config = TrainConfig {
                name: name.into(),
                dataset_id: meta.id.clone(),
                arch,
                epochs,
                batch,
                amp,
                head,
                compute: compute.clone(),
                ..default_cfg()
            };
            let spe = steps_per_epoch(meta.splits.train, batch);
            let curve = Curve::new(fnv1a(id.as_bytes()), quality, meta.classes.len(), &config, spe);
            let (status, last_step, error) = match end {
                Completed => (RunStatus::Completed, curve.total_steps(), None),
                Stopped(s) => (RunStatus::Stopped, s, None),
                Failed(s, e) => (RunStatus::Failed, s, Some(e.to_string())),
            };
            let created = parse_rfc3339(&format!("2026-10-{day}:00Z")).expect("valid date");
            let device = if compute.is_some() {
                format!("NVIDIA GeForce {} (vulkan)", seeded_offer.gpu)
            } else {
                DEVICE.into()
            };
            let mut run = SimRun::new(
                id.into(),
                config,
                meta.classes.clone(),
                spe,
                curve,
                device,
                mid.map(str::to_string),
                false,
                Timeline::Static { created, status, last_step, error },
            )
            .resolved_for(meta.splits.train);
            if let Some(c) = &compute {
                run = run.with_cloud(SimCloud::new(id, CONNECTION, seeded_offer.clone(), c.max_hours));
            }
            if let Some(mid) = mid {
                let snap = run.snap();
                let mname =
                    if matches!(end, Stopped(_)) { format!("{name}-last") } else { format!("{name}-best") };
                let (base, _) = run.build_model(mid.into(), mname, meta.classes.clone(), &snap);
                let basis = EvalBasis::new(&run, entry);
                if mid == "m_53d1" {
                    models.push(StaticModel {
                        basis: basis.clone(),
                        model: Model {
                            id: "m_53d2".into(),
                            name: "fasteners-n-best-f16".into(),
                            bytes: model_bytes(base.params, true),
                            created: rfc3339(snap.finished.unwrap_or(created) + 3600.0),
                            trained_with: None,
                            precision: Some(ModelPrecision::F16),
                            fused: Some(true),
                            source: Some(ModelSource::File),
                            ..base.clone()
                        },
                    });
                }
                models.push(StaticModel { model: base, basis });
            }
            runs.push((Arc::new(run), Arc::clone(entry)));
        }

        let f = &datasets[2];
        let cfg = TrainConfig {
            name: "fasteners-s".into(),
            dataset_id: f.meta().id.clone(),
            arch: S,
            ..default_cfg()
        };
        let spe = steps_per_epoch(f.meta().splits.train, cfg.batch);
        let curve = Curve::new(0x3c02, 0.68, 2, &cfg, spe);
        let clock = LiveClock::new(6.0, 3.0, 12.0, true, 3.0 + 12.3 * 6.0);
        let live = SimRun::new(
            "run_3c02".into(),
            cfg,
            f.meta().classes.clone(),
            spe,
            curve,
            DEVICE.into(),
            None,
            false,
            Timeline::Live(std::sync::Mutex::new(clock)),
        )
        .resolved_for(f.meta().splits.train);
        runs.push((Arc::new(live), Arc::clone(f)));

        MockStore {
            datasets: RwLock::new(datasets),
            retired: RwLock::default(),
            models: RwLock::new(models),
            runs: RwLock::new(runs),
            queue: std::sync::Mutex::default(),
            weights: weights::MockWeights::new(),
            tensor_cores: MockTensorCores::from_env(),
            throughput: crate::throughput::Throughput::in_memory(throughput::table()),
            connections: RwLock::new(match cloud {
                MockCloud::On => vec![cloud::seeded(unix_now())],
                _ => Vec::new(),
            }),
            cloud,
        }
    }
}
