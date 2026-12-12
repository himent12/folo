//! Mock seeding (catalog datasets, runs, models), throughput table, benchmark probe, and run estimates.

use std::sync::{Arc, Mutex, RwLock};

use axum::http::StatusCode;
use folo_api::{
    Arch, BenchmarkReport, BenchmarkRequest, Compute, Head, InferPrecision, Model, ModelPrecision,
    ModelSource, PhaseKind, RunEstimate, RunStatus, Splits, TrainConfig,
};

use crate::error::{Error, Result};
use crate::store::RunOptions;
use crate::throughput::{
    self as tp, DeviceId, InferKey, InferRecord, InferSample, Series, TableFile, TrainKey, TrainRecord,
    TrainSample, reference as tp_ref,
};
use crate::util::{fnv1a, noise, parse_rfc3339, rfc3339, unix_now};

use super::cloud::{self, CONNECTION, MockCloud, SEEDED_OFFER, SimCloud};
use super::datasets::{DatasetEntry, ProcDataset, Theme};
use super::models::{EvalBasis, MockWeights, StaticModel};
use super::runs::{LiveClock, SimRun, Timeline};
use super::{
    CLOUD_RUN, DEVICE, MOCK_GPU, MockStore, MockTensorCores, model_bytes, run_device, steps_per_epoch,
    train_cli,
};

pub(super) fn gpu() -> DeviceId {
    DeviceId { device: "gpu:0".into(), device_name: MOCK_GPU.into() }
}

pub(super) fn cpu() -> DeviceId {
    DeviceId { device: "cpu".into(), device_name: tp_ref::CPU_NAME.into() }
}

fn series(seed: u64, base: f64, spread: f64, count: u64) -> Series {
    let mut s = Series::default();
    for i in 0..count {
        s.push((base * (1.0 + spread * noise(&[seed, i]) as f64) * 10.0).round() / 10.0);
    }
    s
}

fn table() -> TableFile {
    use Arch::{N, S};
    let training = [
        (0x7c01, N, 640, false, (212., 81), (219., 18), (281., 99), 3_652_000_000, 0, "2026-11-07T21:14:09Z"),
        (0x3c01, S, 640, false, (108., 54), (0., 0), (146., 54), 6_871_000_000, 0, "2026-11-06T17:40:51Z"),
        (0x5a03, N, 320, true, (415., 1), (0., 0), (0., 0), 1_103_000_000, 1, "2026-11-08T04:02:33Z"),
    ]
    .into_iter()
    .map(|(seed, arch, imgsz, amp, m, c, v, mem, probes, updated)| TrainRecord {
        key: TrainKey { device: gpu(), arch, imgsz, batch: 16, amp },
        mosaic: series(seed, m.0, 0.04, m.1),
        close_mosaic: series(seed + 1, c.0, 0.03, c.1),
        val: series(seed + 2, v.0, 0.05, v.1),
        startup: series(seed + 3, 5.4, 0.2, v.1.min(3)),
        peak_vram_bytes: Some(mem),
        probes,
        updated: updated.into(),
    })
    .collect();
    TableFile {
        version: 1,
        training,
        inference: vec![InferRecord {
            key: InferKey {
                device: gpu(),
                arch: N,
                imgsz: 640,
                precision: InferPrecision::F32,
                tensor_cores: false,
            },
            total: series(0x31aa, 6.1, 0.12, 214),
            inference: series(0x31ab, 3.1, 0.1, 214),
            updated: "2026-11-08T05:51:12Z".into(),
        }],
    }
}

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
    pub fn new() -> Self {
        Self::with_cloud(MockCloud::from_env())
    }

    /// [`MockStore::new`] serving `cloud`.
    pub fn with_cloud(cloud: MockCloud) -> Self {
        use Arch::{L, M, N, S};
        use End::{Completed, Failed, Stopped};
        use Theme::{Fasteners, Shapes, Traffic};

        let ds = |id, name, theme, classes: &[&str], (w, h), (tr, va, te), seed, day, broken| {
            let classes = classes.iter().map(|s| (*s).to_string()).collect();
            let splits = Splits { train: tr, val: va, test: te };
            Arc::new(DatasetEntry::Proc(ProcDataset::new(
                id,
                name,
                theme,
                classes,
                w,
                h,
                splits,
                seed,
                format!("2026-10-{day}:00Z"),
                broken,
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
        for (id, name, ds_i, arch, epochs, batch, quality, day, end, mid) in defs {
            let (entry, meta) = (&datasets[ds_i], datasets[ds_i].meta());
            let compute = (id == CLOUD_RUN && cloud != MockCloud::Off).then(|| Compute {
                connection_id: CONNECTION.into(),
                offer_id: SEEDED_OFFER.into(),
                max_hours: folo_api::DEFAULT_MAX_HOURS,
                disk_gb: None,
                swarm_size: 1,
            });
            let config = TrainConfig {
                name: name.into(),
                dataset_id: meta.id.clone(),
                arch,
                epochs,
                batch,
                amp: id == CLOUD_RUN,
                head: if id == "run_1a02" { Head::O2o } else { Head::O2m },
                compute: compute.clone(),
                ..default_cfg()
            };
            let total_steps = epochs as u64 * steps_per_epoch(meta.splits.train, batch);
            let (status, last_step, error) = match end {
                Completed => (RunStatus::Completed, total_steps, None),
                Stopped(s) => (RunStatus::Stopped, s, None),
                Failed(s, e) => (RunStatus::Failed, s, Some(e.to_string())),
            };
            let created = parse_rfc3339(&format!("2026-10-{day}:00Z")).expect("valid date");
            let device = run_device(compute.is_some().then_some(&seeded_offer), &config.device);
            let sc = compute
                .as_ref()
                .map(|c| SimCloud::new(id, CONNECTION, "runpod", seeded_offer.clone(), c.max_hours));
            let tl = Timeline::Static { created, status, last_step, error };
            let run = SimRun::for_dataset(
                id.into(),
                config,
                meta,
                (fnv1a(id.as_bytes()), quality),
                device,
                mid.map(str::to_string),
                (false, tl, RunOptions::default(), sc),
            );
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
        let clock = LiveClock::new(6.0, 3.0, 12.0, true, 3.0 + 12.3 * 6.0);
        let live = SimRun::for_dataset(
            "run_3c02".into(),
            cfg,
            f.meta(),
            (0x3c02, 0.68),
            DEVICE.into(),
            None,
            (false, Timeline::Live(Mutex::new(clock)), RunOptions::default(), None),
        );
        runs.push((Arc::new(live), Arc::clone(f)));

        Self {
            datasets: RwLock::new(datasets),
            retired: RwLock::default(),
            models: RwLock::new(models),
            runs: RwLock::new(runs),
            queue: Mutex::default(),
            weights: MockWeights::new(),
            tensor_cores: MockTensorCores::from_env(),
            throughput: crate::throughput::Throughput::in_memory(table()),
            connections: RwLock::new(if cloud == MockCloud::On {
                vec![cloud::seeded(unix_now())]
            } else {
                Vec::new()
            }),
            cloud,
            worlds: super::world::MockWorlds::new(),
        }
    }

    pub(super) fn estimate_run_impl(&self, config: TrainConfig, options: RunOptions) -> Result<RunEstimate> {
        let (config, options, ds, offer) = self.prepare_run(config, options, false)?;
        let (meta, splits) = (ds.meta(), ds.meta().splits);
        let aug =
            folo_data::AugmentConfig { close_mosaic: config.augment.close_mosaic, ..Default::default() };
        let device = match (&offer, config.device.as_str()) {
            (Some(offer), _) => crate::cloud::estimate_device(offer),
            (None, "cpu") => cpu(),
            _ => gpu(),
        };
        let mut estimate = self.throughput.estimate(&tp::EstimateInput {
            device,
            arch: config.arch,
            imgsz: config.imgsz,
            amp: config.amp,
            batch: config.batch,
            epochs: config.epochs,
            mosaic: config.augment.mosaic > 0.0,
            close_mosaic_epochs: aug.close_mosaic_epochs(config.epochs),
            train_images: splits.train,
            val_images: if splits.val == 0 { splits.train } else { splits.val },
        });
        let cmd = train_cli(&config, meta, options.arch.as_deref(), options.auto_batch);
        estimate.cli = crate::cli::with_swarm_options(
            cmd,
            &config,
            options.arch.as_deref(),
            options.max_preempt_retries,
        )
        .ok()
        .map(|c| c.cli);
        if let Some(c) = config.compute.as_ref().filter(|c| c.swarm_size > 1) {
            return Ok(crate::cloud::swarm_estimate(estimate, c.swarm_size));
        }
        Ok(match (offer, &config.compute) {
            (Some(offer), Some(c)) => crate::cloud::cloud_estimate(estimate, &offer, c.max_hours),
            _ => estimate,
        })
    }

    pub(super) fn benchmark_impl(&self, req: BenchmarkRequest) -> Result<BenchmarkReport> {
        crate::probe::check(&req)?;
        if self.active_user_run().is_some() {
            return Err(Error::conflict(
                "run_active",
                "a training run is queued or running; a probe now would measure both slower",
            )
            .hint("wait until it finishes (or stop it), then probe again"));
        }
        let amp = req.amp && self.tensor_cores == MockTensorCores::On;
        if req.amp && !amp {
            let reason = self.tensor_cores.capabilities().amp.reason.unwrap_or_default();
            return Err(Error::new(StatusCode::NOT_IMPLEMENTED, "not_supported", reason));
        }
        let gpu = gpu();
        let seed = fnv1a(format!("{:?}{}{}{}", req.arch, req.imgsz, req.batch, amp).as_bytes());
        let ips = (tp_ref::train(true, req.arch, req.imgsz, amp).mosaic
            * (1.0 + 0.04 * noise(&[seed, 1]) as f64)
            * 10.0)
            .round()
            / 10.0;
        let trained = self.throughput.record_train(TrainSample {
            key: TrainKey { device: gpu.clone(), arch: req.arch, imgsz: req.imgsz, batch: req.batch, amp },
            phase: PhaseKind::Mosaic,
            train_imgs_per_s: Some(ips),
            val_imgs_per_s: None,
            startup_s: None,
            peak_vram_bytes: Some(tp_ref::memory(req.arch, req.imgsz, req.batch, amp)),
            probe: true,
        });
        let (latency, forward, _) = tp_ref::infer(true, req.arch, req.imgsz, InferPrecision::F32);
        let calls = (req.budget_s * 0.4 * 1000.0 / latency).clamp(5.0, 500.0) as u64;
        let key = InferKey {
            device: gpu.clone(),
            arch: req.arch,
            imgsz: req.imgsz,
            precision: InferPrecision::F32,
            tensor_cores: false,
        };
        let mut inferred = None;
        for i in 0..calls.min(tp::WINDOW as u64) {
            let k = 1.0 + 0.08 * noise(&[seed, 100 + i]) as f64;
            inferred = Some(self.throughput.record_infer(InferSample {
                key: key.clone(),
                total_ms: (latency + 0.9) * k,
                inference_ms: forward * k,
            }));
        }
        let inference = tp::infer_row(&inferred.expect("at least 5 predictions"));
        Ok(BenchmarkReport {
            device: gpu.device,
            device_name: gpu.device_name,
            train_imgs_per_s: ips,
            train_batches: ((req.budget_s * 0.6 * 0.7 * ips) / req.batch as f64).max(1.0) as u64,
            latency_ms: inference.latency_ms,
            predictions: calls,
            elapsed_s: ((req.budget_s + 1.8) * 10.0).round() / 10.0,
            training: tp::train_row(&trained),
            inference,
        })
    }
}
