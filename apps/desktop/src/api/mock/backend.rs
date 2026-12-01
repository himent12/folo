//! [`Backend`] for the mock: every call answered from the fixtures and the simulated clock.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::api::time;
use crate::api::*;
use crate::synth::hash;

use super::cloud::{Ended, cloud_providers, no_connection, no_instance, offers_of, secret_hint, unencrypted};
use super::predictions::fake_predictions;
use super::throughput::with_reference;
use super::training::{epoch_line, log_cloud_end};
use super::{
    CPU_NAME, GPU_NAME, MOCK_NOW, MockBackend, STEP_DT, ensure, err, find_run, find_run_mut, log_line,
    thumb_size,
};

macro_rules! delegate_benches {
    ($(fn $method:ident(&self $(, $arg:ident : $ty:ty)*) -> ApiResult<$ret:ty> => $target:ident;)*) => {
        $(
            fn $method(&self $(, $arg: $ty)*) -> ApiResult<$ret> {
                self.check()?;
                self.benches.$target($($arg,)* (&self.datasets, &self.models))
            }
        )*
    };
    (empty $(fn $method:ident(&self) -> ApiResult<Vec<$ret:ty>> => $target:ident;)*) => {
        $(
            fn $method(&self) -> ApiResult<Vec<$ret>> {
                self.check()?;
                if self.empty && self.benches.enabled { return Ok(Vec::new()); }
                self.benches.$target((&self.datasets, &self.models))
            }
        )*
    };
    (pixels $(fn $method:ident(&self $(, $arg:ident : $ty:ty)*) -> ApiResult<ImageData> => $target:ident;)*) => {
        $(
            fn $method(&self $(, $arg: $ty)*) -> ApiResult<ImageData> {
                self.check()?;
                self.pixels_check()?;
                self.benches.$target($($arg,)* (&self.datasets, &self.models))
            }
        )*
    };
    (events $(fn $method:ident(&self, id: &str) -> ApiResult<$ret:ty> => $target:ident;)*) => {
        $(
            fn $method(&self, id: &str) -> ApiResult<$ret> {
                self.check()?;
                crate::api::mock_bench::MockBench::$target(self.benches.clone(), id, self.datasets.clone(), self.models.clone())
            }
        )*
    };
}

impl Backend for MockBackend {
    fn describe(&self) -> String {
        if self.fail { "127.0.0.1:7878".into() } else { "Built-in demo".into() }
    }
    fn now(&self) -> i64 {
        self.sim_now()
    }
    fn health(&self) -> ApiResult<Health> {
        self.check()?;
        Ok(Health {
            status: "ok".into(),
            version: "0.1.0".into(),
            api: folo_api::API_VERSION.into(),
            mock: true,
            features: Vec::new(),
        })
    }

    fn system(&self) -> ApiResult<SystemResponse> {
        self.faults.system_calls.fetch_add(1, Ordering::SeqCst);
        self.check()?;
        let wobble =
            if self.frozen { 0.0 } else { (self.started.elapsed().as_secs_f32() * 0.7).sin() * 0.02 };
        let live = !self.empty
            && self
                .runs
                .lock()
                .unwrap()
                .iter()
                .any(|f| f.cloud.is_none() && Self::snapshot(f).status == RunStatus::Running);
        let system = SystemInfo {
            cpu: CpuInfo {
                name: CPU_NAME.into(),
                threads: 32,
                util: if live { 0.31 + wobble } else { 0.04 },
            },
            memory: MemoryInfo { used_bytes: 23_100_000_000, total_bytes: 68_719_476_736 },
            gpus: vec![GpuInfo {
                ordinal: 0,
                name: GPU_NAME.into(),
                backend: GpuBackend::Vulkan,
                memory_bytes: 17_171_480_576,
                util: Some(if live { 0.94 + wobble } else { 0.02 }),
            }],
        };
        let capabilities = Capabilities {
            device: "gpu:0".into(),
            shader_f16: true,
            tensor_cores: TensorCoreSupport { available: true, enabled: true, reason: None },
            amp: AmpSupport { available: true, reason: None },
        };
        let mut features: Vec<String> = [
            "queue_control",
            "weights_onnx",
            folo_api::FEATURE_EXPORT_ONNX_SWITCHES,
            "export_dynamic_axes",
            "run_estimate",
            "run_cli",
            "throughput",
            "benchmark",
            FEATURE_THRESHOLD_CALIBRATION,
            crate::arch::FEATURE_FOLO2_ARCH,
            folo_api::FEATURE_CLOUD,
        ]
        .into_iter()
        .map(Into::into)
        .collect();
        if self.benches.enabled {
            features.extend(
                [
                    folo_api::FEATURE_VISION_BENCH,
                    FEATURE_BENCH_GENERATED_SOURCE,
                    folo_api::FEATURE_AGENT_LABELING,
                ]
                .into_iter()
                .map(Into::into),
            );
        }
        self.hold_point("system");
        Ok(SystemResponse {
            system,
            data_dir: self.faults.data_dir.clone(),
            features,
            capabilities: Some(capabilities),
            gpu_pool: None,
        })
    }

    fn datasets(&self) -> ApiResult<Vec<Dataset>> {
        self.list_or_empty("datasets", || {
            self.datasets
                .iter()
                .filter(|d| !self.is_removed(&d.ds.id))
                .map(|d| Dataset { stats: None, ..d.ds.clone() })
                .collect()
        })
    }

    fn dataset(&self, id: &str) -> ApiResult<Dataset> {
        let r = (|| {
            self.check()?;
            if let Some((code, msg)) = self.faults.broken.lock().unwrap().get(id) {
                return Err(err(code, msg.clone()));
            }
            let mut ds = self.fixture(id)?.ds.clone();
            if let Some(rev) = self.faults.revisions.lock().unwrap().get(id) {
                ds.revision = Some(rev.clone());
            }
            Ok(ds)
        })();
        self.hold_point("dataset");
        r
    }

    fn dataset_issues(&self, id: &str) -> ApiResult<IssuePage> {
        self.check()?;
        let broken = self.fixture(id)?.ds.stats.as_ref().map_or(0, |s| s.broken_labels);
        let (warning, error) = (broken / 3, broken - broken / 3);
        let mut counts = IssueCounts { error, warning, info: 0, by_kind: Default::default() };
        if error > 0 {
            counts.by_kind.insert("class_out_of_range".into(), error);
        }
        if warning > 0 {
            counts.by_kind.insert("box_out_of_bounds".into(), warning);
        }
        self.hold_point("issues");
        Ok(IssuePage { total: broken, issues: Vec::new(), counts })
    }

    fn images(&self, id: &str, q: &ImageQuery) -> ApiResult<ImagePage> {
        self.faults.image_lists.lock().unwrap().push((id.into(), q.clone()));
        self.check()?;
        {
            let mut fail = self.faults.fail_images_from.lock().unwrap();
            if let Some((from, e, once)) = fail.as_ref()
                && q.offset >= *from
            {
                let e = e.clone();
                if *once {
                    *fail = None;
                }
                drop(fail);
                self.hold_point("images");
                return Err(e);
            }
        }
        let f = self.fixture(id)?;
        let matching: Vec<&ImageInfo> = f
            .images
            .iter()
            .filter(|im| q.split.is_none_or(|s| im.split == s))
            .filter(|im| q.class.is_none_or(|c| im.boxes.iter().any(|b| b.class == c)))
            .collect();
        let limit = if q.limit == 0 { 100 } else { q.limit } as usize;
        let page = ImagePage {
            total: matching.len() as u64,
            images: matching.into_iter().skip(q.offset as usize).take(limit).cloned().collect(),
        };
        self.hold_point("images");
        Ok(page)
    }

    fn image(&self, dataset_id: &str, image_id: &str, thumb: Option<u32>) -> ApiResult<ImageData> {
        self.hold_point(&format!("pixels {dataset_id} {image_id}"));
        self.pixels_check()?;
        let f = self.fixture(dataset_id)?;
        let index: u32 = image_id
            .strip_prefix("img_")
            .and_then(|n| n.parse::<u32>().ok())
            .and_then(|n| n.checked_sub(1))
            .filter(|&i| (i as usize) < f.images.len())
            .ok_or_else(|| err("image_not_found", format!("No image {image_id}")))?;
        let meta = &f.images[index as usize];
        let (w, h, _) = thumb_size(meta.width, meta.height, thumb);
        let key = (dataset_id.into(), image_id.into(), w);
        if let Some(px) = self.image_cache.lock().unwrap().get(&key) {
            return Ok(ImageData::Rgba { width: w, height: h, pixels: px.to_vec() });
        }
        let pixels = f.scene(index).render(w, h);
        let mut cache = self.image_cache.lock().unwrap();
        if cache.len() > 600 {
            cache.clear();
        }
        cache.insert(key, Arc::new(pixels.clone()));
        Ok(ImageData::Rgba { width: w, height: h, pixels })
    }

    fn models(&self) -> ApiResult<Vec<Model>> {
        self.list_or_empty("models", || {
            self.models
                .iter()
                .filter(|m| !m.run_id.as_ref().is_some_and(|r| self.is_removed(r)))
                .cloned()
                .collect()
        })
    }

    fn model_eval(&self, id: &str) -> ApiResult<ModelEval> {
        self.eval_for(id)
    }
    fn val_thresholds(
        &self,
        m: &str,
        d: &str,
        s: Split,
    ) -> ApiResult<Option<folo_vision::ThresholdCalibration>> {
        self.val_thresholds_for(m, d, s)
    }
    fn model_arch(&self, id: &str) -> ApiResult<Option<String>> {
        self.check()?;
        Ok(self.model_archs.lock().unwrap().get(id).cloned())
    }
    fn known_archs(
        &self,
    ) -> (std::collections::HashMap<String, String>, std::collections::HashMap<String, String>) {
        (self.run_archs.lock().unwrap().clone(), self.model_archs.lock().unwrap().clone())
    }
    fn export_model(&self, id: &str, format: &str) -> ApiResult<ExportResult> {
        self.export_model_with_options(
            id,
            ModelExportOptions::plain(if format == "onnx" { "onnx" } else { "folo-f16" }),
        )
    }
    fn export_model_with_options(&self, id: &str, opts: ModelExportOptions) -> ApiResult<ExportResult> {
        self.check()?;
        let m = self.model(id)?;
        let (suffix, bytes) = match opts.format {
            "onnx" => (
                format!(
                    "{}{}.onnx",
                    if opts.decode { "-decoded" } else { "" },
                    if opts.half { "-f16" } else { "" }
                ),
                if opts.half { (m.bytes / 2) + 80_000 } else { m.bytes + 120_000 },
            ),
            _ => ("-f16.folo".into(), m.bytes / 2),
        };
        Ok(ExportResult { path: format!("D:/folo/models/{}{suffix}", m.name), bytes })
    }

    fn runs(&self) -> ApiResult<Vec<Run>> {
        self.list_or_empty("runs", || self.runs.lock().unwrap().iter().map(Self::snapshot).collect())
    }
    fn run(&self, id: &str) -> ApiResult<Run> {
        self.check()?;
        Ok(Self::snapshot(find_run(&self.runs.lock().unwrap(), id)?))
    }
    fn create_run(&self, config: TrainConfig) -> ApiResult<Run> {
        self.create_run_inner(config, None)
    }
    fn create_run_with_arch(&self, config: TrainConfig, arch_override: Option<&str>) -> ApiResult<Run> {
        self.create_run_inner(config, arch_override)
    }
    fn run_cli(&self, id: &str) -> ApiResult<CliCommand> {
        self.check()?;
        let arch = self.run_archs.lock().unwrap().get(id).cloned();
        let runs = self.runs.lock().unwrap();
        Ok(self.cli_for(&find_run(&runs, id)?.run.config, arch.as_deref()))
    }
    fn throughput(&self) -> ApiResult<ThroughputTable> {
        self.check()?;
        let (training, inference) = self.measured.lock().unwrap().clone();
        Ok(with_reference(training, inference))
    }
    fn benchmark(&self, req: &BenchmarkRequest) -> ApiResult<BenchmarkReport> {
        self.benchmark_for(req)
    }
    fn estimate_run(&self, config: &TrainConfig) -> ApiResult<RunEstimate> {
        self.estimate_for(config, None)
    }
    fn estimate_run_with_arch(
        &self,
        config: &TrainConfig,
        arch_override: Option<&str>,
    ) -> ApiResult<RunEstimate> {
        self.estimate_for(config, arch_override)
    }

    fn queue_run(&self, id: &str, _req: QueueRequest) -> ApiResult<Run> {
        self.check()?;
        let mut runs = self.runs.lock().unwrap();
        let f = find_run_mut(&mut runs, id)?;
        ensure!(
            f.run.status == RunStatus::Queued,
            err("run_not_queued", "This run is no longer waiting in the queue")
        );
        f.run.queue_position = Some(1);
        Ok(f.run.clone())
    }

    fn delete_run(&self, id: &str) -> ApiResult<()> {
        self.check()?;
        let mut runs = self.runs.lock().unwrap();
        let i = runs
            .iter()
            .position(|f| f.run.id == id)
            .ok_or_else(|| err("run_not_found", format!("No run {id}")))?;
        let snap = Self::snapshot(&runs[i]);
        ensure!(
            !snap.status.is_active() || snap.never_started(),
            err("run_active", format!("run '{id}' is still active"))
                .with_hint(format!("stop it first: POST /api/runs/{id}/stop"))
        );
        runs.remove(i);
        self.faults.removed.lock().unwrap().insert(id.into());
        Ok(())
    }

    fn delete_dataset(&self, id: &str, files: bool) -> ApiResult<()> {
        self.check()?;
        self.fixture(id)?;
        ensure!(!files, err("invalid_query", "Only a dataset FOLO generated can go with its files"));
        self.faults.removed.lock().unwrap().insert(id.into());
        Ok(())
    }

    fn stop_run(&self, id: &str) -> ApiResult<Run> {
        self.check()?;
        let run = {
            let mut runs = self.runs.lock().unwrap();
            let f = find_run_mut(&mut runs, id)?;
            ensure!(Self::snapshot(f).status.is_active(), err("run_not_active", "This run is not running"));
            let now = time::format(self.sim_now());
            if let Some(sim) = f.cloud.as_mut() {
                sim.ended = Some((sim.elapsed(), Ended::Stopped));
                f.logs.push(log_line(
                    now,
                    LogLevel::Warn,
                    "stop requested; collecting the checkpoint and releasing the instance",
                ));
            } else {
                (f.step, f.live, f.run.status, f.run.finished) =
                    (Self::current_step(f), None, RunStatus::Stopped, Some(now.clone()));
                let epoch = f.step / f.run.steps_per_epoch;
                f.logs.push(log_line(now.clone(), LogLevel::Warn, "stop requested; finishing current step"));
                f.logs.push(log_line(now, LogLevel::Info, format!("saved last checkpoint (epoch {epoch})")));
            }
            Self::snapshot(f)
        };
        self.hold_point("stop");
        Ok(run)
    }

    fn metrics(&self, id: &str) -> ApiResult<RunMetrics> {
        self.check()?;
        Self::take_fault(&self.faults.fail_metrics)?;
        let metrics = {
            let runs = self.runs.lock().unwrap();
            let f = find_run(&runs, id)?;
            let step = Self::current_step(f);
            RunMetrics {
                steps: (1..=step).map(|i| f.curve.step(i)).collect(),
                epochs: (1..=(step / f.run.steps_per_epoch) as u32).map(|e| f.curve.epoch(e)).collect(),
            }
        };
        self.hold_point(&format!("metrics {id}"));
        Ok(metrics)
    }

    fn samples(&self, id: &str, epoch: Option<u32>) -> ApiResult<RunSamples> {
        self.check()?;
        self.hold_point(&format!("samples {id}"));
        let (curve, dataset_id, done) = {
            let runs = self.runs.lock().unwrap();
            let f = find_run(&runs, id)?;
            (
                f.curve.clone(),
                f.run.config.dataset_id.clone(),
                (Self::current_step(f) / f.run.steps_per_epoch) as u32,
            )
        };
        let epoch = epoch.unwrap_or(done).min(done);
        let q = (curve.quality(epoch) * curve.map_max / 0.75).clamp(0.05, 1.0);
        let names = self.fixture(&dataset_id).map(|f| f.ds.classes.clone()).unwrap_or_default();
        let samples = self
            .val_images(&dataset_id)
            .into_iter()
            .take(16)
            .map(|(i, im)| Sample {
                image_id: im.id.clone(),
                dataset_id: dataset_id.clone(),
                width: im.width,
                height: im.height,
                truth: im.boxes.clone(),
                pred: fake_predictions(
                    &im.boxes,
                    im.width,
                    im.height,
                    q,
                    &names,
                    hash(id) ^ i as u64 ^ (epoch as u64) << 20,
                ),
            })
            .collect();
        Ok(RunSamples { epoch, samples })
    }

    fn logs(&self, id: &str) -> ApiResult<RunLogs> {
        self.check()?;
        let mut runs = self.runs.lock().unwrap();
        let f = find_run_mut(&mut runs, id)?;
        log_cloud_end(f);
        let trains_at = time::parse(&f.run.created).unwrap_or(MOCK_NOW) + 10;
        let done = (Self::current_step(f) / f.run.steps_per_epoch) as u32;
        let per_epoch = (f.run.steps_per_epoch as f64 * STEP_DT) as i64 + 1;
        let stamp = |e: u32| match &f.cloud {
            Some(sim) => sim.at(sim.step_at(e as u64 * f.run.steps_per_epoch)),
            None => time::format(trains_at + e as i64 * per_epoch),
        };
        let mut lines: Vec<LogLine> = (1..=done)
            .map(|e| log_line(stamp(e), LogLevel::Info, epoch_line(e, f.run.epochs, &f.curve.epoch(e))))
            .collect();
        lines.extend(f.logs.iter().cloned());
        lines.sort_by(|a, b| a.t.cmp(&b.t));
        let total = lines.len() as u64;
        if lines.len() > 1000 {
            lines.drain(..lines.len() - 1000);
        }
        if let Some(sim) = f.cloud.as_mut() {
            sim.read = (f.logs.len(), done);
        }
        Ok(RunLogs { lines, total })
    }

    fn events(&self, id: &str) -> ApiResult<Subscription> {
        Self::take_fault(&self.faults.fail_events)?;
        self.events_for(id)
    }
    fn cloud_providers(&self) -> ApiResult<Vec<CloudProvider>> {
        self.check()?;
        Ok(cloud_providers())
    }
    fn cloud_connections(&self) -> ApiResult<Vec<CloudConnection>> {
        self.check()?;
        Ok(self.connections.lock().unwrap().clone())
    }

    fn connect_cloud(&self, req: &ConnectCloud) -> ApiResult<CloudConnection> {
        self.check()?;
        let provider = cloud_providers().into_iter().find(|p| p.id == req.provider).ok_or_else(|| {
            err("provider_not_found", format!("No cloud provider {}", req.provider))
                .with_hint("GET /api/cloud/providers lists them.")
        })?;
        let val = |k: &str| req.values.get(k).map(|v| v.trim()).filter(|v| !v.is_empty());
        if let Some(f) = provider.fields.iter().find(|f| f.required && val(&f.key).is_none()) {
            return Err(err("invalid_body", format!("{} is missing", f.label)));
        }
        if provider.fields.iter().any(|f| f.secret && val(&f.key).is_some_and(|v| v.contains("bad"))) {
            return Err(err("cloud_auth_failed", format!("{} rejected these credentials", provider.name))
                .with_hint("Check that the key is current and allowed to manage pods."));
        }
        let now = time::format(self.sim_now());
        let url = val("url").map(str::to_string);
        let mut conns = self.connections.lock().unwrap();
        let base = if req.name.trim().is_empty() { provider.name.clone() } else { req.name.trim().into() };
        let name = (1..)
            .map(|n| if n == 1 { base.clone() } else { format!("{base} {n}") })
            .find(|n| !conns.iter().any(|c| &c.name == n))
            .unwrap_or(base);
        let conn = CloudConnection {
            id: format!("cc_{:04x}", hash(&format!("{name}{}", conns.len())) & 0xFFFF),
            provider: provider.id.clone(),
            name,
            created: now.clone(),
            status: CloudConnectionStatus::Ok,
            account: Some(match &url {
                Some(u) => u.split("://").nth(1).unwrap_or(u).trim_end_matches('/').into(),
                None => "you@example.com".into(),
            }),
            balance_usd: provider.provisions.then_some(42.17),
            error: None,
            note: url.as_deref().filter(|u| unencrypted(u)).map(|_| {
                "Unencrypted http://: the token and the data cross the network in the clear. Use https:// (a TLS proxy or a tunnel).".into()
            }),
            checked: Some(now),
            values: provider
                .fields
                .iter()
                .filter_map(|f| val(&f.key).map(|v| (f.key.clone(), if f.secret { secret_hint(v) } else { v.into() })))
                .collect(),
        };
        conns.push(conn.clone());
        Ok(conn)
    }

    fn check_cloud(&self, id: &str) -> ApiResult<CloudConnection> {
        self.check()?;
        let mut conns = self.connections.lock().unwrap();
        let c = conns.iter_mut().find(|c| c.id == id).ok_or_else(|| no_connection(id))?;
        c.checked = Some(time::format(self.sim_now()));
        Ok(c.clone())
    }

    fn disconnect_cloud(&self, id: &str) -> ApiResult<()> {
        self.check()?;
        let name = self.connection(id)?.name;
        let in_use = self.runs.lock().unwrap().iter().any(|f| {
            f.cloud.as_ref().is_some_and(|s| s.base.connection_id == id)
                && (Self::snapshot(f).status.is_active()
                    || f.cloud
                        .as_ref()
                        .and_then(|s| s.instance(&f.run.id))
                        .is_some_and(|i| i.status.is_alive()))
        });
        if in_use {
            return Err(err("connection_in_use", format!("{name} has a live instance or an active run"))
                .with_hint("Terminate its instances in Settings › Cloud, or wait for its runs to end."));
        }
        self.connections.lock().unwrap().retain(|c| c.id != id);
        Ok(())
    }

    fn cloud_offers(&self, connection: &str, _refresh: bool) -> ApiResult<CloudOfferList> {
        self.check()?;
        Ok(CloudOfferList {
            offers: offers_of(&self.connection(connection)?)?,
            fetched: time::format(self.sim_now()),
        })
    }

    fn cloud_instances(&self) -> ApiResult<Vec<CloudInstance>> {
        self.check()?;
        Self::take_fault(&self.faults.fail_instances)?;
        self.list_or_empty("instances", || {
            let week_ago = time::format(self.sim_now() - 7 * 86_400);
            let mut list: Vec<CloudInstance> = self
                .runs
                .lock()
                .unwrap()
                .iter()
                .filter_map(|f| f.cloud.as_ref().map(|s| (s, &f.run.id)))
                .flat_map(|(s, id)| s.instance(id).into_iter().chain(s.prior_instances(id)))
                .filter(|i| i.ended.as_ref().is_none_or(|e| *e >= week_ago))
                .collect();
            list.sort_by(|a, b| {
                b.status.is_alive().cmp(&a.status.is_alive()).then(b.created.cmp(&a.created))
            });
            list
        })
    }

    fn terminate_instance(&self, id: &str) -> ApiResult<CloudInstance> {
        self.check()?;
        let mut runs = self.runs.lock().unwrap();
        let f = runs
            .iter_mut()
            .find(|f| f.cloud.as_ref().is_some_and(|s| s.base.instance_id.as_deref() == Some(id)))
            .ok_or_else(|| no_instance(id))?;
        let run_id = f.run.id.clone();
        if let Some(sim) =
            f.cloud.as_mut().filter(|s| s.instance(&run_id).is_some_and(|i| i.status.is_alive()))
        {
            let now = sim.elapsed();
            sim.release_error = None;
            if sim.released_by(now).is_none() {
                super::training::log_cloud_end_at(f, now);
                let sim = f.cloud.as_mut().unwrap();
                sim.ended = Some((sim.ended.map_or(now, |(e, _)| e.min(now)), Ended::InstanceLost));
                sim.lost_at = Some(now);
                let t = sim.at(now);
                f.logs.push(log_line(
                    t,
                    LogLevel::Error,
                    format!("cloud: instance {id} was terminated by hand"),
                ));
            }
        }
        f.cloud.as_ref().and_then(|s| s.instance(&run_id)).ok_or_else(|| no_instance(id))
    }

    fn predict(&self, req: &PredictRequest) -> ApiResult<PredictResponse> {
        let r = self.predict_for(req);
        self.hold_point("predict");
        r
    }

    fn bench_catalog(&self) -> ApiResult<BenchCatalog> {
        self.check()?;
        self.benches.catalog()
    }

    delegate_benches! { empty
        fn benches(&self) -> ApiResult<Vec<Bench>> => list;
        fn label_jobs(&self) -> ApiResult<Vec<LabelJob>> => jobs;
    }
    delegate_benches! { pixels
        fn bench_image(&self, id: &str, image_id: &str, condition: Option<(&str, u8)>, thumb: Option<u32>) -> ApiResult<ImageData> => image_pixels;
        fn label_image(&self, job_id: &str, image_id: &str, thumb: Option<u32>) -> ApiResult<ImageData> => label_image_pixels;
    }
    delegate_benches! { events
        fn bench_events(&self, id: &str) -> ApiResult<BenchSubscription> => events;
        fn label_events(&self, id: &str) -> ApiResult<LabelSubscription> => label_events;
    }
    delegate_benches! {
        fn create_bench(&self, req: &CreateBench) -> ApiResult<Bench> => create;
        fn create_generated_bench(&self, req: &CreateGeneratedBench) -> ApiResult<Bench> => create_generated;
        fn update_bench(&self, id: &str, req: &UpdateBench) -> ApiResult<Bench> => update;
        fn delete_bench(&self, id: &str) -> ApiResult<()> => delete;
        fn design_bench(&self, id: &str, req: &DesignBench) -> ApiResult<BenchDesign> => design;
        fn bench_images(&self, id: &str, offset: u32, limit: u32, condition: Option<(&str, u8)>) -> ApiResult<BenchImagePage> => images;
        fn bench_entries(&self, id: &str) -> ApiResult<Vec<BenchEntry>> => entries;
        fn bench_entry(&self, id: &str, entry_id: &str) -> ApiResult<BenchEntry> => entry;
        fn start_bench_entry(&self, id: &str, req: &StartBenchEntry) -> ApiResult<BenchEntry> => start_entry;
        fn send_bench_predictions(&self, id: &str, entry_id: &str, req: &BenchPredictions) -> ApiResult<BenchEntry> => send_predictions;
        fn finish_bench_entry(&self, id: &str, entry_id: &str) -> ApiResult<BenchEntry> => finish_entry;
        fn bench_result(&self, id: &str, entry_id: &str) -> ApiResult<BenchResult> => result;
        fn bench_entry_images(&self, id: &str, entry_id: &str, sort: &str, offset: u32, limit: u32) -> ApiResult<BenchEntryImagePage> => entry_images;
        fn stop_bench_entry(&self, id: &str, entry_id: &str) -> ApiResult<BenchEntry> => stop_entry;
        fn delete_bench_entry(&self, id: &str, entry_id: &str) -> ApiResult<()> => delete_entry;
        fn bench_loops(&self, id: &str) -> ApiResult<Vec<BenchLoop>> => loops;
        fn start_bench_loop(&self, id: &str, req: &StartBenchLoop) -> ApiResult<BenchLoop> => start_loop;
        fn stop_bench_loop(&self, id: &str, loop_id: &str) -> ApiResult<BenchLoop> => stop_loop;
        fn delete_bench_loop(&self, id: &str, loop_id: &str) -> ApiResult<()> => delete_loop;
        fn label_agents(&self) -> ApiResult<Vec<LabelAgent>> => agents;
        fn create_label_job(&self, req: &CreateLabelJob) -> ApiResult<LabelJob> => create_label_job;
        fn delete_label_job(&self, id: &str) -> ApiResult<()> => delete_label_job;
        fn import_label_images(&self, id: &str, req: &ImportLabelImages) -> ApiResult<LabelImagesAdded> => import_label_images;
        fn label_images(&self, id: &str, offset: u32, limit: u32) -> ApiResult<LabelImagePage> => label_images;
        fn update_label_image(&self, job_id: &str, image_id: &str, req: &UpdateLabelImage) -> ApiResult<LabelImage> => update_label_image;
        fn delete_label_image(&self, job_id: &str, image_id: &str) -> ApiResult<()> => delete_label_image;
        fn start_labeling(&self, id: &str, req: &StartLabeling) -> ApiResult<LabelJob> => start_labeling;
        fn stop_labeling(&self, id: &str) -> ApiResult<LabelJob> => stop_labeling;
        fn label_logs(&self, id: &str) -> ApiResult<RunLogs> => label_logs;
        fn create_label_dataset(&self, id: &str, req: &LabelDatasetRequest) -> ApiResult<Dataset> => create_label_dataset;
    }
}
