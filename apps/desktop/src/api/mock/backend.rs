//! [`Backend`] for the mock: every call answered from the fixtures, predictions, and simulated clock.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::api::time;
use crate::api::*;
use crate::synth::{Rng, hash};

use super::cloud::{Ended, cloud_providers};
use super::training::{epoch_line, log_cloud_end, with_reference};
use super::{
    CPU_NAME, GPU_NAME, MOCK_NOW, MockBackend, STEP_DT, ensure, err, find_run, find_run_mut, log_line,
    thumb_size,
};

fn pr_params(ap: f32) -> (f32, f32) {
    if ap * 7. / 6. <= 1. { (ap * 7. / 6., 6.) } else { (1., ap / (1. - ap).max(1e-3)) }
}

fn pr_at(r1: f32, k: f32, r: f32) -> f32 {
    if r > r1 { 0. } else { 1. - (r / r1).powf(k) }
}

fn scored_box(class: u32, names: &[String], score: f32, [x1, y1, x2, y2]: [f32; 4]) -> ScoredBox {
    ScoredBox { class, name: names.get(class as usize).cloned().unwrap_or_default(), score, x1, y1, x2, y2 }
}

fn fake_predictions(truth: &[BBox], w: u32, h: u32, q: f32, names: &[String], seed: u64) -> Vec<ScoredBox> {
    let classes = names.len().max(1) as u32;
    let mut rng = Rng::new(seed);
    let mut out = Vec::new();
    for b in truth {
        if b.class >= classes || rng.f32() > 0.55 + 0.44 * q {
            continue;
        }
        let (bw, bh, j) = (b.x2 - b.x1, b.y2 - b.y1, (1.0 - q) * 0.12 + 0.015);
        let x1 = (b.x1 + rng.normal() * j * bw).clamp(0.0, w as f32);
        let y1 = (b.y1 + rng.normal() * j * bh).clamp(0.0, h as f32);
        let x2 = (b.x2 + rng.normal() * j * bw).clamp(x1 + 1.0, w as f32);
        let y2 = (b.y2 + rng.normal() * j * bh).clamp(y1 + 1.0, h as f32);
        let class = if rng.f32() < (1.0 - q) * 0.18 { rng.below(classes) } else { b.class };
        let score = (0.45 + 0.5 * q * rng.range(0.75, 1.0) + 0.04 * rng.normal()).clamp(0.26, 0.99);
        out.push(scored_box(class, names, score, [x1, y1, x2, y2]));
    }
    let fps = if rng.f32() < (1.0 - q) * 0.9 { 1 + rng.below(2) } else { 0 };
    for _ in 0..fps {
        let s = w.min(h) as f32 * rng.range(0.05, 0.15);
        let (x1, y1, c) = (rng.range(0.0, w as f32 - s), rng.range(0.0, h as f32 - s), rng.below(classes));
        out.push(scored_box(c, names, rng.range(0.26, 0.48), [x1, y1, x1 + s, y1 + s]));
    }
    out
}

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

macro_rules! delegate_worlds {
    ($(fn $method:ident(&self $(, $arg:ident : $ty:ty)*) -> ApiResult<$ret:ty> => $target:ident;)*) => {
        $(
            fn $method(&self $(, $arg: $ty)*) -> ApiResult<$ret> {
                self.check()?;
                self.worlds.$target($($arg),*)
            }
        )*
    };
    (empty $(fn $method:ident(&self) -> ApiResult<$ret:ty> => $target:ident;)*) => {
        $(
            fn $method(&self) -> ApiResult<$ret> {
                self.check()?;
                self.worlds.$target(self.empty)
            }
        )*
    };
    (now $(fn $method:ident(&self $(, $arg:ident : $ty:ty)*) -> ApiResult<$ret:ty> => $target:ident;)*) => {
        $(
            fn $method(&self $(, $arg: $ty)*) -> ApiResult<$ret> {
                self.check()?;
                self.worlds.$target($($arg,)* self.sim_now())
            }
        )*
    };
    (pixels $(fn $method:ident(&self $(, $arg:ident : $ty:ty)*) -> ApiResult<ImageData> => $target:ident;)*) => {
        $(
            fn $method(&self $(, $arg: $ty)*) -> ApiResult<ImageData> {
                self.check()?;
                self.pixels_check()?;
                self.worlds.$target($($arg),*)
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
            folo_api::FEATURE_COLAB_SWARM,
            folo_api::FEATURE_WORLD_MODELS,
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
        self.check()?;
        let m = self.model(id)?;
        let metrics = m.metrics.unwrap_or(ModelMetrics {
            map50: 0.5,
            map50_95: 0.3,
            precision: 0.5,
            recall: 0.5,
            best_f1_conf: None,
        });
        let run_ds = self
            .runs
            .lock()
            .unwrap()
            .iter()
            .find(|f| m.run_id.as_deref() == Some(&*f.run.id))
            .map(|f| f.run.config.dataset_id.clone());
        let ds = run_ds
            .and_then(|id| self.fixture(&id).ok())
            .or_else(|| self.datasets.iter().find(|d| d.ds.classes == m.classes))
            .map(|d| &d.ds);
        let split = if ds.is_some_and(|d| d.splits.val == 0) { Split::Train } else { Split::Val };
        let images =
            ds.map_or(800, |d| if split == Split::Val { d.splits.val } else { d.splits.train }) as u32;
        let split_fallback = (split != Split::Val).then(|| {
            folo_api::SplitFallback::empty_split(
                Split::Val,
                split,
                ds.map_or("?", |d| &d.name),
                images as u64,
            )
        });
        let n = m.classes.len();
        let mut rng = Rng::new(hash(id));
        let spread: Vec<f32> = (0..n).map(|c| 1.0 + 0.07 * rng.normal() - 0.025 * c as f32).collect();
        let mean = (spread.iter().sum::<f32>() / n.max(1) as f32).max(1e-3);
        let per_class: Vec<ClassMetrics> = (0..n as u32)
            .map(|c| {
                let d = spread[c as usize] / mean;
                let ap = (metrics.map50 * d).min(0.995);
                let (r1, k) = pr_params(ap);
                let (recall, precision) = (1..=200)
                    .map(|i| (i as f32 / 200., pr_at(r1, k, i as f32 / 200.)))
                    .max_by(|a, b| {
                        (2. * a.0 * a.1 / (a.0 + a.1).max(1e-6))
                            .total_cmp(&(2. * b.0 * b.1 / (b.0 + b.1).max(1e-6)))
                    })
                    .unwrap_or((metrics.recall, metrics.precision));
                ClassMetrics {
                    class: c,
                    map50: ap,
                    map50_95: (metrics.map50_95 * d).min(0.99),
                    precision,
                    recall,
                }
            })
            .collect();
        let pr = per_class
            .iter()
            .map(|cm| {
                let (r1, k) = pr_params(cm.map50);
                let mut recall: Vec<f32> =
                    (0..=100).map(|i| i as f32 / 100.).take_while(|&r| r == 0. || r < r1).collect();
                recall.push(r1);
                let precision = recall.iter().map(|&r| if r >= r1 { 0. } else { pr_at(r1, k, r) }).collect();
                PrCurve { class: cm.class, recall, precision, ap50: cm.map50 }
            })
            .collect();
        let mut confusion = vec![vec![0u32; n + 1]; n + 1];
        for t in 0..n {
            let count = 900 + rng.below(500);
            let hit = (count as f32 * per_class[t].recall) as u32;
            confusion[t][t] = hit;
            let mut left = count - hit;
            for (p, cell) in confusion[t].iter_mut().enumerate().take(n) {
                if p != t {
                    let share = (left as f32 * rng.range(0.05, 0.25)) as u32;
                    *cell += share;
                    left -= share;
                }
            }
            confusion[t][n] = left;
            confusion[n][t] = (count as f32 * (1.0 - per_class[t].precision) * 0.6) as u32;
        }
        Ok(ModelEval {
            pr,
            confusion,
            per_class,
            images,
            best_f1_conf: metrics.best_f1_conf,
            dataset_id: ds.map(|d| d.id.clone()),
            dataset_name: ds.map(|d| d.name.clone()),
            split: Some(split),
            split_fallback,
            confusion_conf: Some(0.25),
            confusion_iou: Some(0.45),
        })
    }

    fn val_thresholds(
        &self,
        model_id: &str,
        dataset_id: &str,
        split: Split,
    ) -> ApiResult<Option<folo_vision::ThresholdCalibration>> {
        self.check()?;
        let ds = self.fixture(dataset_id)?;
        let images = match split {
            Split::Train => ds.ds.splits.train,
            Split::Val => ds.ds.splits.val,
            Split::Test => ds.ds.splits.test,
        };
        ensure!(
            images > 0,
            err("invalid_dataset", format!("Dataset '{}' has no {} images", ds.ds.name, split.as_str()))
        );
        let (m, ev) = (self.model(model_id)?, self.model_eval(model_id)?);
        let r3 = |v: f32| (v * 1000.0).round() / 1000.0;
        let r4 = |v: f32| (v * 10000.0).round() / 10000.0;
        let f1_of = |p: f32, r: f32| if p + r > 0.0 { r4(2.0 * p * r / (p + r)) } else { 0.0 };
        let base_conf = m.metrics.and_then(|mm| mm.best_f1_conf).unwrap_or(0.35).clamp(0.05, 0.95);
        let seed = hash(model_id) ^ hash(dataset_id);
        let per_class: Vec<folo_vision::ClassThreshold> = ev
            .per_class
            .iter()
            .map(|c| {
                let jitter =
                    ((hash(&format!("{seed}:{}:{}", c.class, split.as_str())) % 17) as f32 - 8.0) * 0.015;
                let (precision, recall) = (c.precision.clamp(0.0, 1.0), c.recall.clamp(0.0, 1.0));
                let truths = ((images.max(1) * 2) / ev.per_class.len().max(1) as u64).max(1);
                let preds = ((truths as f32) * (recall / precision.max(0.05))).round().max(0.0) as u64;
                folo_vision::ClassThreshold {
                    class: c.class,
                    best_conf: r3((base_conf + jitter).clamp(0.05, 0.95)),
                    best_f1: f1_of(precision, recall),
                    precision,
                    recall,
                    truths,
                    preds,
                }
            })
            .collect();
        let macro_f1 = if per_class.is_empty() {
            0.0
        } else {
            r4(per_class.iter().map(|c| c.best_f1).sum::<f32>() / per_class.len() as f32)
        };
        let (gp, gr) =
            m.metrics.map_or((0.0, 0.0), |mm| (mm.precision.clamp(0.0, 1.0), mm.recall.clamp(0.0, 1.0)));
        let global = if per_class.is_empty() {
            folo_vision::OperatingPoint::default()
        } else {
            folo_vision::OperatingPoint {
                best_conf: r3(base_conf),
                best_f1: f1_of(gp, gr),
                precision: gp,
                recall: gr,
            }
        };
        Ok(Some(folo_vision::ThresholdCalibration { global, per_class, macro_f1 }))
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
        self.connect_cloud_impl(req)
    }

    fn check_cloud(&self, id: &str) -> ApiResult<CloudConnection> {
        self.check_cloud_impl(id)
    }

    fn disconnect_cloud(&self, id: &str) -> ApiResult<()> {
        self.disconnect_cloud_impl(id)
    }

    fn cloud_offers(&self, connection: &str, _refresh: bool) -> ApiResult<CloudOfferList> {
        self.cloud_offers_impl(connection)
    }

    fn cloud_instances(&self) -> ApiResult<Vec<CloudInstance>> {
        self.cloud_instances_impl()
    }

    fn terminate_instance(&self, id: &str) -> ApiResult<CloudInstance> {
        self.terminate_instance_impl(id)
    }

    fn predict(&self, req: &PredictRequest) -> ApiResult<PredictResponse> {
        let r = (|| {
            self.check()?;
            let m = self.model(&req.model_id)?;
            let q = m.metrics.as_ref().map_or(0.5, |m| m.map50_95 / 0.8).clamp(0.1, 1.0);
            let (w, h, raw, seed) = match &req.input {
                PredictInput::Dataset { dataset_id, image_id } => {
                    let im = self
                        .fixture(dataset_id)?
                        .images
                        .iter()
                        .find(|im| &im.id == image_id)
                        .ok_or_else(|| err("image_not_found", format!("No image {image_id}")))?;
                    let p = fake_predictions(
                        &im.boxes,
                        im.width,
                        im.height,
                        q,
                        &m.classes,
                        hash(image_id) ^ hash(&m.id),
                    );
                    (im.width, im.height, p, hash(image_id))
                }
                PredictInput::File { name, bytes } => {
                    let (w, h) = image::ImageReader::new(std::io::Cursor::new(bytes.as_slice()))
                        .with_guessed_format()
                        .ok()
                        .and_then(|r| r.into_dimensions().ok())
                        .ok_or_else(|| {
                            err("unsupported_image", format!("Could not decode {name}"))
                                .with_hint("FOLO reads JPEG and PNG images.")
                        })?;
                    let seed = bytes.iter().step_by(97).fold(hash(name), |h, &b| h.rotate_left(5) ^ b as u64);
                    let mut rng = Rng::new(seed);
                    let (n, s) = (2 + rng.below(4), w.min(h) as f32);
                    let p = (0..n)
                        .map(|_| {
                            let bw = rng.range(0.12, 0.32) * s;
                            let bh = bw * rng.range(0.7, 1.4);
                            let (x1, y1) =
                                (rng.range(0.0, w as f32 - bw), rng.range(0.0, (h as f32 - bh).max(1.0)));
                            scored_box(
                                rng.below(m.classes.len() as u32),
                                &m.classes,
                                rng.range(0.3, 0.92),
                                [x1, y1, x1 + bw, (y1 + bh).min(h as f32)],
                            )
                        })
                        .collect();
                    (w, h, p, seed)
                }
            };
            let mut boxes: Vec<ScoredBox> = raw
                .into_iter()
                .filter(|b| {
                    let t = req
                        .per_class_conf
                        .as_ref()
                        .and_then(|m| m.get(&b.class).copied())
                        .unwrap_or(req.conf);
                    if req.conf_inclusive { b.score >= t } else { b.score > t }
                })
                .collect();
            boxes.sort_by(|a, b| b.score.total_cmp(&a.score));
            boxes.truncate(req.max_det as usize);
            let scale = match m.arch.as_str() {
                "folo-n" => 1.0,
                "folo-s" => 1.7,
                "folo-m" => 3.1,
                _ => 5.4,
            } * (m.imgsz as f32 / 640.0).powi(2);
            let mut rng = Rng::new(seed ^ 0x71);
            let (pre, inf, post) = (
                0.62 + 0.1 * rng.f32(),
                2.9 * scale * (1.0 + 0.05 * rng.normal()),
                0.14 + 0.02 * boxes.len() as f32,
            );
            Ok(PredictResponse {
                model_id: m.id.clone(),
                image: ImageSize { width: w, height: h },
                boxes,
                timing: Timing {
                    preprocess_ms: pre as f64,
                    inference_ms: inf as f64,
                    postprocess_ms: post as f64,
                    total_ms: (pre + inf + post) as f64,
                },
                device: "gpu:0".into(),
                cold: false,
            })
        })();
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

    delegate_worlds! { empty
        fn world_datasets(&self) -> ApiResult<WorldDatasetList> => datasets;
        fn world_runs(&self) -> ApiResult<WorldRunList> => runs;
        fn world_models(&self) -> ApiResult<WorldModelList> => models;
    }
    fn world_create_run(&self, req: &WorldTrainConfig) -> ApiResult<WorldRun> {
        self.check()?;
        let cloud_target = match req.compute.as_ref() {
            Some(c) => Some(self.compute_offer_for_device(c, &req.device)?),
            None => None,
        };
        self.worlds.create_run(req, cloud_target, self.sim_now())
    }

    delegate_worlds! { now
        fn world_create_synthetic_dataset(&self, req: &SyntheticWorldDataset) -> ApiResult<WorldDataset> => create_synthetic_dataset;
        fn world_stop_run(&self, id: &str) -> ApiResult<WorldRun> => stop_run;
        fn world_create_session(&self, req: &CreateWorldSession) -> ApiResult<WorldSession> => create_session;
    }
    delegate_worlds! { pixels
        fn world_episode_frame(&self, id: &str, episode_id: &str, frame: u32) -> ApiResult<ImageData> => episode_frame;
        fn world_session_frame(&self, id: &str, key: &str) -> ApiResult<ImageData> => session_frame;
    }
    delegate_worlds! {
        fn world_envs(&self) -> ApiResult<WorldEnvList> => envs;
        fn world_dataset(&self, id: &str) -> ApiResult<WorldDataset> => dataset;
        fn world_delete_dataset(&self, id: &str) -> ApiResult<()> => delete_dataset;
        fn world_episodes(&self, id: &str, split: Option<Split>, offset: u64, limit: u64) -> ApiResult<WorldEpisodePage> => episodes;
        fn world_episode(&self, id: &str, episode_id: &str) -> ApiResult<WorldEpisodeDetail> => episode;
        fn world_run(&self, id: &str) -> ApiResult<WorldRun> => run;
        fn world_delete_run(&self, id: &str) -> ApiResult<()> => delete_run;
        fn world_run_metrics(&self, id: &str) -> ApiResult<WorldRunMetrics> => run_metrics;
        fn world_model(&self, id: &str) -> ApiResult<WorldModel> => model;
        fn world_eval_model(&self, id: &str, req: &WorldEvalRequest) -> ApiResult<WorldEvalReport> => eval_model;
        fn world_export_model(&self, id: &str, req: &WorldExportSpec) -> ApiResult<WorldExportResult> => export_model;
        fn world_step_session(&self, id: &str, req: &WorldStepRequest) -> ApiResult<WorldStepResponse> => step_session;
        fn world_reset_session(&self, id: &str, req: &WorldResetRequest) -> ApiResult<WorldSession> => reset_session;
        fn world_rollout_session(&self, id: &str, req: &WorldRolloutRequest) -> ApiResult<WorldRolloutResponse> => rollout_session;
        fn world_delete_session(&self, id: &str) -> ApiResult<()> => delete_session;
    }
}
