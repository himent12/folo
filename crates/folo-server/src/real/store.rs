//! [`Store`] for [`RealStore`].

use std::path::{Path, PathBuf};
use std::time::Instant;

use axum::body::Bytes;
use axum::http::StatusCode;
use folo_api::{
    BenchmarkReport, BenchmarkRequest, Capabilities, CliCommand, CloudConnection, CloudInstance,
    CloudOfferList, CloudProvider, ConnectCloud, CreateUpload, Dataset, DatasetFormat, ExportResult,
    ExportSpec, GpuInfo, GpuPool, ImagePage, ImageSize, InferPrecision, Model, ModelEval, PredictResponse,
    RegisterDataset, Run, RunEstimate, RunLogs, RunMetrics, RunSamples, SyntheticDataset, ThroughputTable,
    TrainConfig, Upload, UploadCreated, UploadKind, Uploaded, ValReport, ValRequest,
};
use folo_core::Device;
use folo_vision::PredictConfig;

use crate::bench::Benches;
use crate::cloud::{self};
use crate::engine::{self, engine_error};
use crate::error::{Error, Result};
use crate::index::{data_error, decode_image, read_image_with, requested_path, write_atomic};
use crate::label::Labeler;
use crate::runs::{CheckpointSnapshot, run_model_id};
use crate::store::{
    ImageData, ImageQuery, IssueQuery, LogsQuery, MetricsQuery, PredictInput, PredictSource, QueueMove,
    Store, Subscription, Weights, WeightsFormat, weights_file_name,
};
use crate::throughput::{EstimateInput, InferKey, InferSample};
use crate::uploads::Uploads;
use crate::util::slug;

use super::datasets::Naming;
use super::models::cli_weights;
use super::training::{RunTarget, check_trainable, run_cloud, upload_fingerprint};
use super::{MAX_SYNTHETIC_IMAGES, RealStore, SHUTDOWN_WAIT, State};

impl Store for RealStore {
    fn is_mock(&self) -> bool {
        false
    }

    fn gpus(&self) -> Vec<GpuInfo> {
        engine::gpus()
    }

    fn prepare_gpus(&self) {
        engine::adapters();
    }

    fn capabilities(&self) -> Option<Capabilities> {
        Some(engine::capabilities())
    }

    fn gpu_pool(&self) -> Option<GpuPool> {
        engine::gpu_pool()
    }

    fn data_dir(&self) -> Option<&Path> {
        Some(&self.data_dir)
    }

    fn features(&self) -> &'static [&'static str] {
        &[
            folo_api::FEATURE_UPLOADS,
            folo_api::FEATURE_RUN_CURSORS,
            folo_api::FEATURE_RUN_CHECKPOINT,
            folo_api::FEATURE_CLOUD,
            crate::store::FEATURE_CLOUD_SPOT_RESUME,
        ]
    }

    fn throughput(&self) -> Result<ThroughputTable> {
        let auto = engine::device_id(engine::resolve("auto")?);
        let mut devices = vec![auto.clone()];
        if auto.is_gpu() {
            devices.push(engine::device_id(Device::Cpu));
        }
        Ok(self.throughput.table(&auto, &devices))
    }

    fn estimate_run(&self, config: TrainConfig) -> Result<RunEstimate> {
        self.estimate_run_with_options(config, crate::store::RunOptions::default())
    }

    fn estimate_run_with_auto_batch(
        &self,
        config: TrainConfig,
        auto_batch: crate::store::AutoBatchOptions,
    ) -> Result<RunEstimate> {
        self.estimate_run_with_options(
            config,
            crate::store::RunOptions { auto_batch, arch: None, max_preempt_retries: None },
        )
    }

    fn estimate_run_with_options(
        &self,
        mut config: TrainConfig,
        mut options: crate::store::RunOptions,
    ) -> Result<RunEstimate> {
        crate::store::check_auto_batch_options(&options.auto_batch)?;
        crate::store::check_arch_override(options.arch.as_deref())?;
        if options.auto_batch.enabled && config.compute.is_some() {
            return Err(Error::new(
                StatusCode::BAD_REQUEST,
                "invalid_config",
                "auto_batch is not supported for cloud runs yet (pass an explicit integer `batch` for cloud compute)",
            )
            .hint("pick an integer `batch` for cloud runs, or omit `compute` to use auto-batch locally"));
        }
        let e = self.entry(&config.dataset_id)?;
        let idx = self.fresh_index(&e)?;
        // POST /api/runs' own checks, except the name's length: Studio's New run asks with the name as it is being
        // typed, says a long one at its field, and keeps showing the estimate meanwhile.
        check_trainable(&idx)?;
        let (weights, target) = self.run_settings(&mut config, &mut options.arch)?;
        let check = folo_vision::TrainConfig::from_api_with_arch(&config, options.arch.as_deref())
            .map_err(engine_error)?;
        // A cloud run's time is the reference's: nothing measured here says how fast the offer's GPU is.
        let (device, cloud) = match target {
            RunTarget::Cloud(c) => {
                let (compute, _, offer) = *c;
                (cloud::estimate_device(&offer), Some((offer, compute.max_hours)))
            }
            RunTarget::Local(device) => (engine::device_id(device), None),
        };
        let (train, val) = (idx.splits.train, idx.splits.val);
        let cli = crate::cli::train_command(
            &config,
            &e.reg().path,
            e.reg().format,
            weights.as_ref().map(cli_weights).as_deref(),
        );
        let cli = crate::cli::with_arch(cli, options.arch.as_deref());
        let cli = crate::cli::with_auto_batch(
            cli,
            &config,
            options.auto_batch.enabled.then_some(options.auto_batch),
        );
        let mut estimate = self.throughput.estimate(&EstimateInput {
            device,
            arch: config.arch,
            imgsz: config.imgsz,
            amp: config.amp,
            batch: config.batch,
            epochs: config.epochs,
            mosaic: config.augment.mosaic > 0.0,
            close_mosaic_epochs: check.augment.close_mosaic_epochs(config.epochs),
            train_images: train,
            val_images: if val == 0 { train } else { val },
        });
        estimate.cli = Some(cli.cli);
        Ok(match cloud {
            Some((offer, max_hours)) => cloud::cloud_estimate(estimate, &offer, max_hours),
            None => estimate,
        })
    }

    fn run_cli(&self, id: &str) -> Result<CliCommand> {
        let e = self.runs.get(id)?;
        let config = e.run().config;
        let mut cli_config = config.clone();
        if let Some(optimizer) = crate::cli::recorded_optimizer(e.dir()) {
            cli_config.optimizer = optimizer;
            if optimizer != folo_api::Optimizer::Auto
                && let Some(lr0) = crate::cli::recorded_lr0(e.dir())
            {
                cli_config.lr0 = lr0;
            }
        }
        crate::cli::check_optimizer(&cli_config)?;
        // A published model by its name; any other by the file the run started from.
        let weights = match (&config.weights, e.weights()) {
            (Some(w), _) if folo_api::weights::find(w).is_some() => Some(w.clone()),
            (_, Some(p)) => Some(folo_api::json::path(&p)),
            _ => None,
        };
        let ds = e.dataset();
        let cmd = crate::cli::train_command(&cli_config, &ds.path, ds.format, weights.as_deref());
        let arch = crate::cli::recorded_arch(e.dir()).or_else(|| e.arch_override());
        let cmd = crate::cli::with_arch(cmd, arch.as_deref());
        let cmd = crate::cli::with_recorded_v2_recipe(cmd, &cli_config, arch.as_deref(), e.dir());
        // An `auto` run repeats with the rule it trained with (made before rule 3: SGD, not MuSGD, for long runs),
        // and every run with its warmup floor (made before the key: 100 iterations).
        let rule = crate::cli::recorded_auto_rule(e.dir());
        let cmd = crate::cli::with_auto_rule(cmd, &cli_config, rule);
        // A transfer run whose command has no `--weights` keeps its MuSGD step weights (rule 5 vs 4, §8.2).
        let (transfer, weights) =
            (crate::cli::recorded_transfer(e.dir()), crate::cli::recorded_musgd_weights(e.dir()));
        let cmd = crate::cli::with_transfer(cmd, &cli_config, rule, transfer, weights);
        let cmd = crate::cli::with_warmup_floor(cmd, crate::cli::recorded_warmup_floor(e.dir()));
        // A fine-tune keeps its EMA window (made before the key: the default window, §8.5).
        let cmd = crate::cli::with_ema_run_fraction(cmd, crate::cli::recorded_ema_run_fraction(e.dir()));
        // A run continued from a distillation run's checkpoint keeps its teacher.
        let cmd = crate::cli::with_distill(cmd, crate::cli::recorded_distill(e.dir()));
        // A run started with GPU VRAM-budget auto-batch repeats with its auto-batch flags (both while queued
        // before `config.json` exists and once started).
        let persisted_auto = e.auto_batch();
        let auto_batch = crate::cli::recorded_auto_batch(e.dir())
            .or_else(|| persisted_auto.enabled.then_some(persisted_auto));
        Ok(crate::cli::with_auto_batch(cmd, &cli_config, auto_batch))
    }

    fn benchmark(&self, req: BenchmarkRequest) -> Result<BenchmarkReport> {
        crate::probe::check(&req)?;
        let _gpu = self.idle.using();
        let device = engine::resolve(&self.device)?;
        _gpu.on(device);
        let _gate = self.runs.probe_gate()?;
        crate::probe::run(&req, device, self.precision, &self.throughput)
    }

    fn list_datasets(&self) -> Result<Vec<Dataset>> {
        // A registry that could not be read at start loaded no dataset: that is an error to show (with how to fix
        // it), not "no datasets yet" (x3-server-7).
        self.registry_loaded()?;
        let list = self.entries.read().unwrap().snapshot_vec();
        Ok(list
            .iter()
            .map(|e| {
                let idx = match &e.slot.lock().unwrap().state {
                    State::Ready(i) => Some(i.clone()),
                    _ => None,
                };
                Dataset { stats: None, revision: None, ..Self::meta(&e.reg(), idx.as_deref()) }
            })
            .collect())
    }

    fn register_dataset(&self, req: RegisterDataset) -> Result<Dataset> {
        self.register(req.name.map_or(Naming::Default, Naming::Given), requested_path(&req.path)?, req.format)
    }

    fn register_dataset_tracked(&self, req: RegisterDataset) -> Result<(Dataset, Option<String>)> {
        self.register_tracked(
            req.name.map_or(Naming::Default, Naming::Given),
            requested_path(&req.path)?,
            req.format,
            true,
        )
    }

    fn create_synthetic(&self, req: SyntheticDataset) -> Result<Dataset> {
        let bad = |m: String| Error::new(StatusCode::BAD_REQUEST, "invalid_body", m);
        if req.name.trim().is_empty() {
            return Err(bad("name must not be empty".into()));
        }
        if !(1..=MAX_SYNTHETIC_IMAGES).contains(&req.images) {
            return Err(bad(format!("images must be in 1..={MAX_SYNTHETIC_IMAGES}")));
        }
        if !(32..=4096).contains(&req.imgsz) {
            return Err(bad("imgsz must be in 32..=4096".into()));
        }
        let names: Vec<String> = req.classes.iter().map(|c| c.trim().to_string()).collect();
        let shapes = folo_data::synthetic::shapes_for(&names).map_err(|e| bad(e.to_string()))?;
        let cfg = folo_data::synthetic::SyntheticConfig {
            images: req.images as usize,
            classes: shapes,
            names,
            imgsz: req.imgsz,
            seed: req.seed,
            vary_aspect: false,
            val_fraction: 0.2,
            // A sample set passes FOLO's own health checks: Studio warns past 10% tiny boxes, and the generator's
            // default (a fifth of the objects 8 to 28 px across) makes about 27%. A few small ones stay (about 6%).
            small_fraction: 0.05,
            ..Default::default()
        };
        // Registration would refuse it (a registry not loaded at start): said before anything is generated.
        self.registry_loaded()?;
        let dir = self.claim_dataset_dir(&slug(&req.name, "synthetic"))?;
        let claim = claim_generated(&dir)?;
        let t0 = Instant::now();
        // Only a folder this call claimed is removed: no other writer can have put a file in it.
        if let Err(e) = folo_data::synthetic::write_yolo_with_progress(
            &cfg,
            claim,
            folo_data::ImageFormat::Jpeg(90),
            |_| {},
        ) {
            let _ = std::fs::remove_dir_all(&dir);
            return Err(data_error(e, &dir.to_string_lossy()));
        }
        tracing::info!(path = %dir.display(), images = cfg.images, secs = t0.elapsed().as_secs_f32(), "generated");
        let path = dir.to_string_lossy().into_owned();
        // A registration that fails writes nothing to the registry: the generated folder would be nobody's.
        self.register(Naming::Unique(req.name.trim().to_string()), path, DatasetFormat::Yolo).inspect_err(
            |_| {
                let _ = std::fs::remove_dir_all(&dir);
            },
        )
    }

    fn get_dataset(&self, id: &str) -> Result<Dataset> {
        let e = self.entry(id)?;
        let idx = self.fresh_index(&e)?;
        Ok(Self::meta(&e.reg(), Some(&idx)))
    }

    fn list_images(&self, id: &str, q: &ImageQuery) -> Result<ImagePage> {
        let e = self.entry(id)?;
        Ok(self.fresh_index(&e)?.list_images(q))
    }

    fn list_issues(&self, id: &str, q: &IssueQuery) -> Result<folo_api::IssuePage> {
        let e = self.entry(id)?;
        Ok(self.fresh_index(&e)?.list_issues(q))
    }

    fn image(&self, id: &str, image_id: &str, thumb: Option<u32>) -> Result<ImageData> {
        let e = self.entry(id)?;
        let path = e.current()?.image_path(image_id)?;
        if let Some(side) = thumb
            && folo_data::guard::check(&path).is_ok()
            && let Ok(md) = std::fs::metadata(&path)
        {
            let key = super::thumbs::ThumbKey {
                dataset_id: id.to_string(),
                path: path.clone(),
                side,
                stamp: super::thumbs::ImageStamp::from_metadata(&md),
            };
            if let Some(bytes) = self.thumbs.lock().unwrap_or_else(|p| p.into_inner()).get(&key) {
                return Ok(ImageData { content_type: "image/jpeg", bytes, immutable: false });
            }
            let cache = self.thumbs_dir(id);
            let data = read_image_with(&path, Some(side), Some(&cache), |file, bytes| {
                e.write_cache(|| {
                    if let Err(err) = write_atomic(file, bytes) {
                        tracing::warn!("caching thumbnail {}: {err}", file.display());
                    }
                })
            })?;
            // Only cache if the file did not change mid-read and the dataset was not unregistered meanwhile
            // (preserving the `e.deleted -> self.thumbs` lock order with `unregister`).
            if let Ok(after) = std::fs::metadata(&path)
                && super::thumbs::ImageStamp::from_metadata(&after) == key.stamp
            {
                let deleted = e.deleted.lock().unwrap_or_else(|p| p.into_inner());
                if !*deleted {
                    self.thumbs.lock().unwrap_or_else(|p| p.into_inner()).insert(key, data.bytes.clone());
                }
            }
            return Ok(data);
        }
        let cache = thumb.map(|_| self.thumbs_dir(id));
        read_image_with(&path, thumb, cache.as_deref(), |file, bytes| {
            e.write_cache(|| {
                if let Err(err) = write_atomic(file, bytes) {
                    tracing::warn!("caching thumbnail {}: {err}", file.display());
                }
            })
        })
    }

    fn delete_dataset(&self, id: &str) -> Result<()> {
        // Exclusive (briefly), so no run is admitted for the dataset while its identity changes (`RealStore::files`).
        let _files = self.files.write().unwrap_or_else(|p| p.into_inner());
        self.unregister(id)
    }

    fn delete_dataset_if_unused(&self, id: &str, token: &str) -> Result<()> {
        self.unregister_if_unused(id, token)
    }

    fn delete_dataset_files(&self, id: &str) -> Result<()> {
        self.delete_own_dataset(id)
    }

    fn list_models(&self) -> Result<Vec<Model>> {
        Ok(self.all_models().into_iter().map(|m| m.model).collect())
    }

    fn list_models_with_arch(&self) -> Result<Vec<(Model, String)>> {
        Ok(self.all_models().into_iter().map(|m| (m.model, m.arch_name)).collect())
    }

    fn get_model(&self, id: &str) -> Result<Model> {
        Ok(self.model(id)?.model)
    }

    fn model_arch(&self, id: &str) -> Result<String> {
        Ok(self.model(id)?.arch_name)
    }

    fn get_model_with_arch(&self, id: &str) -> Result<(Model, String)> {
        let m = self.model(id)?;
        Ok((m.model, m.arch_name))
    }

    fn model_eval(&self, id: &str) -> Result<ModelEval> {
        let _gpu = self.idle.using();
        let m = self.model(id)?;
        let (ds, key) = self.eval_dataset(&m)?;
        let device = engine::resolve(&self.device)?;
        _gpu.on(device);
        self.models.eval(&m, &ds, key.as_deref(), device)
    }

    fn export_model(&self, id: &str, spec: ExportSpec) -> Result<ExportResult> {
        crate::store::check_export(&spec)?;
        let m = self.model(id)?;
        self.models.export(&m, spec)
    }

    fn export_model_with_axes(
        &self,
        id: &str,
        spec: ExportSpec,
        axes: crate::store::DynamicAxes,
    ) -> Result<ExportResult> {
        crate::store::check_export_axes(&spec, axes)?;
        let m = self.model(id)?;
        self.models.export_with_axes(&m, spec, axes)
    }

    fn model_weights(&self, id: &str, format: WeightsFormat) -> Result<Weights> {
        let m = self.model(id)?;
        let name = weights_file_name(&m.model.name, format);
        match format {
            WeightsFormat::Stored => Weights::open(&m.path, id, name),
            WeightsFormat::F16 | WeightsFormat::Onnx(_) => {
                let (path, file) = self.models.derived_weights(&m, format)?;
                Weights::from_file(file, &path, id, name)
            }
        }
    }

    fn list_runs(&self) -> Result<Vec<Run>> {
        Ok(self.runs.list())
    }

    fn create_run(&self, config: TrainConfig) -> Result<Run> {
        self.start_run(config, None)
    }

    fn create_run_with_auto_batch(
        &self,
        config: TrainConfig,
        auto_batch: crate::store::AutoBatchOptions,
    ) -> Result<Run> {
        self.start_run_with_auto_batch(config, None, auto_batch)
    }

    fn create_run_with_options(&self, config: TrainConfig, options: crate::store::RunOptions) -> Result<Run> {
        self.start_run_with_options(config, None, options)
    }

    fn continue_run(&self, checkpoint: &str, config: TrainConfig) -> Result<Run> {
        self.continue_run_with_options(checkpoint, config, crate::store::RunOptions::default())
    }

    fn continue_run_with_options(
        &self,
        checkpoint: &str,
        config: TrainConfig,
        options: crate::store::RunOptions,
    ) -> Result<Run> {
        crate::store::check_max_preempt_retries(options.max_preempt_retries, config.compute.is_some())?;
        if config.weights.is_some() {
            return Err(Error::new(
                StatusCode::BAD_REQUEST,
                "invalid_body",
                "checkpoint and weights cannot be combined: the checkpoint holds the weights",
            ));
        }
        let m = self.model(checkpoint)?;
        // Stage a private snapshot of the checkpoint first, validate that exact snapshot, and hand the staged file
        // to `start_run` so an active trainer updating `last.folo` cannot swap a completed checkpoint underneath
        // admission.
        let staged = stage_checkpoint(&self.data_dir, &m.path)?;
        let file = engine::read_model_file(staged.path())?;
        let Some(ckpt) = file.checkpoint() else {
            return Err(Error::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "invalid_weights",
                format!("model '{checkpoint}' ({}) has no training state to continue", m.model.name),
            )
            .hint("name a full checkpoint (a run's last.folo), or start a new run with `weights` set to the model"));
        };
        let ckpt_cfg = serde_json::from_value::<folo_vision::TrainConfig>(ckpt.train.clone()).ok();
        let done = ckpt.epoch;
        let total = ckpt_cfg.as_ref().map_or(ckpt.sched.epochs, |c| ckpt.sched.epochs.min(c.epochs as u64));
        if done > i64::MAX as u64 {
            return Err(Error::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "invalid_weights",
                format!(
                    "checkpoint '{checkpoint}' ({}) has an out-of-range epoch count ({done})",
                    m.model.name
                ),
            ));
        }
        if ckpt.best.fitness.is_some()
            && (ckpt.best.epoch < 0 || done == 0 || (ckpt.best.epoch as u64) >= done)
        {
            return Err(Error::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "invalid_weights",
                format!(
                    "checkpoint '{checkpoint}' ({}) has inconsistent best epoch {} for {done} completed epoch(s)",
                    m.model.name, ckpt.best.epoch
                ),
            ));
        }
        if done >= total {
            return Err(Error::conflict(
                "run_not_resumable",
                format!(
                    "checkpoint '{checkpoint}' ({}) already completed ({done}/{total} epochs)",
                    m.model.name
                ),
            )
            .hint("start a new run with `weights` set to this model to train further"));
        }
        if done > 0
            && ckpt.best.fitness.is_some()
            && ckpt_cfg
                .as_ref()
                .is_some_and(|c| (done as i64 - 1).saturating_sub(ckpt.best.epoch) >= c.patience as i64)
        {
            return Err(Error::conflict(
                "run_not_resumable",
                format!(
                    "checkpoint '{checkpoint}' ({}) already stopped early after epoch {done} (best epoch {})",
                    m.model.name,
                    ckpt.best.epoch + 1
                ),
            )
            .hint("start a new run with `weights` set to this model to train further"));
        }
        let best = ckpt.best.fitness.filter(|f| f.is_finite()).and_then(|f| {
            u32::try_from(ckpt.best.epoch + 1)
                .ok()
                .map(|epoch| folo_api::BestEpoch { epoch, map50_95: f as f32 })
        });
        let snapshot = CheckpointSnapshot {
            staged: staged.path(),
            origin: &m.path,
            epochs: u32::try_from(total).ok().filter(|&e| e > 0),
            best,
        };
        let ckpt_auto = ckpt_cfg
            .as_ref()
            .filter(|c| c.auto_batch)
            .map(|c| crate::store::AutoBatchOptions {
                enabled: true,
                target_utilization: Some(c.auto_batch_target),
            })
            .unwrap_or_default();
        let ckpt_meta_cfg = &file.metadata().config;
        let ckpt_arch = ckpt_meta_cfg.is_v2().then(|| format!("folo2-{}", ckpt_meta_cfg.scale));
        self.start_run_with_options(
            config,
            Some(snapshot),
            crate::store::RunOptions {
                auto_batch: ckpt_auto,
                arch: ckpt_arch,
                max_preempt_retries: options.max_preempt_retries,
            },
        )
    }

    fn resume_run(&self, id: &str, fields: &serde_json::Map<String, serde_json::Value>) -> Result<Run> {
        // Shared with registration; a deletion of dataset files waits for it (see `RealStore::files`).
        let _files = self.files.read().unwrap_or_else(|p| p.into_inner());
        let (entry, wanted, max_preempt_retries) = self.runs.resume_config(id, fields)?;
        let Some(compute) = wanted.compute.clone() else { return self.runs.resume(&entry, wanted) };
        if entry.auto_batch().enabled {
            return Err(Error::new(
                StatusCode::BAD_REQUEST,
                "invalid_config",
                "auto_batch is not supported for cloud runs yet (resume this run locally, or start a new cloud run with an explicit integer `batch`)",
            ));
        }
        if entry.arch_override().is_some() {
            return Err(Error::new(
                StatusCode::BAD_REQUEST,
                "invalid_config",
                "folo2 architectures are not supported for cloud runs yet (resume this run locally)",
            ));
        }
        cloud::check_device(&wanted)?;
        let (connected, offer) = self.cloud.target(&compute)?;
        // The dataset as it is now (a run whose dataset is no longer registered uploads without a fingerprint).
        let ds = entry.dataset();
        let fingerprint = self
            .entry(&ds.id)
            .and_then(|e| self.fresh_index(&e))
            .ok()
            .map(|idx| upload_fingerprint(ds.format, &idx));
        self.runs.resume_cloud(
            &entry,
            wanted,
            run_cloud(&compute, &connected, offer),
            max_preempt_retries,
        )?;
        self.start_cloud(entry, connected, fingerprint)
    }

    fn get_run(&self, id: &str) -> Result<Run> {
        self.runs.snapshot(id)
    }

    fn get_run_with_preemption(
        &self,
        id: &str,
    ) -> Result<(Run, Option<crate::store::CloudPreemptionStatus>)> {
        let entry = self.runs.get(id)?;
        let run = self.runs.snapshot(id)?;
        let preemption = self.cloud.preemption_status(&entry);
        Ok((run, preemption))
    }

    fn move_run(&self, id: &str, mv: QueueMove) -> Result<Run> {
        self.runs.move_queued(id, mv)
    }

    fn stop_run(&self, id: &str) -> Result<Run> {
        self.runs.stop(id)
    }

    fn delete_run(&self, id: &str) -> Result<()> {
        let dir = self.runs.delete(id)?;
        for (last, f) in [(false, "best.folo"), (true, "last.folo")] {
            self.predictors.forget(&dir.join("weights").join(f));
            let model = run_model_id(id, last);
            let _ =
                std::fs::remove_file(self.data_dir.join("cache").join("eval").join(format!("{model}.json")));
            self.models.forget_weights(&model);
        }
        Ok(())
    }

    fn run_metrics(&self, id: &str, q: &MetricsQuery) -> Result<RunMetrics> {
        self.runs.metrics(id, q)
    }

    fn run_samples(&self, id: &str, epoch: Option<u32>) -> Result<RunSamples> {
        self.samples(id, epoch)
    }

    fn run_logs(&self, id: &str, q: &LogsQuery) -> Result<RunLogs> {
        self.runs.logs(id, q)
    }

    fn subscribe(&self, id: &str) -> Result<Subscription> {
        self.runs.subscribe(id)
    }

    fn subscribe_sse(&self, id: &str) -> Result<crate::store::RunSseSubscription> {
        self.runs.subscribe_sse(id)
    }

    fn predict(&self, input: PredictInput) -> Result<PredictResponse> {
        crate::store::check_predict_options(&input.options)?;
        if let Some(map) = &input.per_class_conf {
            crate::store::check_per_class_conf(map, None)?;
        }
        let _gpu = self.idle.using();
        let path = match &input.source {
            PredictSource::Dataset { dataset_id, image_id } => {
                let e = self.entry(dataset_id)?;
                Some(e.current()?.image_path(image_id)?)
            }
            PredictSource::Upload(_) => None,
        };
        let m = self.model(&input.model_id)?;
        if let Some(map) = &input.per_class_conf {
            crate::store::check_per_class_conf(map, Some(m.model.classes.len()))?;
        }
        crate::store::check_predict_workload(&input.options, m.model.imgsz, None)?;
        let device = engine::resolve(&self.device)?;
        _gpu.on(device);
        // Throughput samples: only a warm predictor's calls with no run queued or training from before the decode
        // (it counts in `total_ms`) to the end, and none taken up or let go meanwhile.
        let activity = self.runs.activity();
        let idle = !self.runs.busy();
        let t0 = Instant::now();
        let decoded = match (&input.source, &path) {
            (PredictSource::Upload(bytes), _) => folo_data::decode(bytes).map_err(|err| {
                // An upload has no path, so the codec's message stands alone.
                let why = match err {
                    folo_data::DataError::Image { message, .. } => message,
                    e => e.to_string(),
                };
                Error::new(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "image_decode_failed",
                    format!("not an image: {why}"),
                )
                .hint("send a JPEG, PNG, BMP or WebP file")
            })?,
            (_, Some(p)) => decode_image(p)?,
            _ => unreachable!("dataset sources have a path"),
        };
        let decode_ms = t0.elapsed().as_secs_f64() * 1e3;
        crate::store::check_predict_workload(
            &input.options,
            m.model.imgsz,
            Some((decoded.width, decoded.height)),
        )?;
        let mut options = input.options;
        // Enforce top-level `max_det` as a hard response cap across standard, tiled, and TTA predictions.
        if let Some(tile) = &mut options.tile {
            tile.max_det = tile.max_det.min(input.max_det as usize);
        }
        if let Some(tta) = &mut options.tta {
            tta.max_det = Some(tta.max_det.map_or(input.max_det as usize, |n| n.min(input.max_det as usize)));
        }
        let loaded = self.predictors.get(&m.path, device, self.precision)?;
        let mut guard = loaded.lock().unwrap();
        let warm = guard.warm;
        let p = &mut guard.predictor;
        let cfg = PredictConfig {
            imgsz: p.imgsz(),
            conf: input.conf,
            iou: input.iou,
            max_det: input.max_det as usize,
            rect: true,
            // The model's own head: o2o models predict without NMS.
            head: None,
            ..PredictConfig::default()
        };
        p.set_config(cfg).map_err(engine_error)?;
        // Always overwrite per-class threshold state on the cached predictor so calibrated thresholds never leak
        // into a subsequent uncalibrated request.
        p.set_per_class_conf(input.per_class_conf).map_err(engine_error)?;
        p.set_conf_inclusive(input.conf_inclusive);
        crate::store::check_predict_workload(&options, p.imgsz(), Some((decoded.width, decoded.height)))?;
        let mut pred = p.predict_with_options(&decoded, &options).map_err(engine_error)?;
        // A model's first successful prediction includes warm-up; rejected requests never flip `warm`.
        guard.warm = true;
        pred.detections.truncate(input.max_det as usize);
        let p = &guard.predictor;
        let mut timing = pred.timing.to_api();
        timing.preprocess_ms += decode_ms;
        timing.total_ms += decode_ms;
        let single_pass = options.tile.is_none() && options.tta.is_none();
        if single_pass
            && warm
            && idle
            && !self.runs.busy()
            && self.runs.activity() == activity
            && !m.arch_name.starts_with("folo2-")
        {
            let precision = match p.precision() {
                folo_vision::Precision::F16 => InferPrecision::F16,
                _ => InferPrecision::F32,
            };
            self.throughput.record_infer(InferSample {
                key: InferKey {
                    device: engine::device_id(p.device()),
                    arch: m.model.arch,
                    imgsz: p.imgsz(),
                    precision,
                    tensor_cores: engine::tensor_cores_on(p.device()),
                },
                total_ms: timing.total_ms,
                inference_ms: timing.inference_ms,
            });
        }
        Ok(PredictResponse {
            model_id: m.model.id.clone(),
            image: ImageSize { width: pred.width, height: pred.height },
            boxes: pred.scored_boxes(p.classes()),
            timing,
            device: p.device().to_string(),
            cold: !warm,
        })
    }

    fn val(&self, req: ValRequest) -> Result<ValReport> {
        self.val_extended(req, None).map(|v| v.report)
    }

    fn val_with_diagnostics(
        &self,
        req: ValRequest,
        diag: Option<crate::store::ValDiagConfig>,
    ) -> Result<(ValReport, Option<crate::store::ValDiagnostics>)> {
        self.val_extended(req, diag).map(|v| (v.report, v.diagnostics))
    }

    fn val_extended(
        &self,
        req: ValRequest,
        diag: Option<crate::store::ValDiagConfig>,
    ) -> Result<crate::store::ValExtended> {
        // Validate numeric parameters upfront (matching MockStore::val) before looking up models,
        // re-indexing datasets, or initialising a GPU context.
        crate::models::check_val_params(req.imgsz, req.conf, req.iou)?;
        if let Some(d) = &diag {
            crate::store::check_val_diag_config(d)?;
        }
        let _gpu = self.idle.using();
        let m = self.model(&req.model_id)?;
        let e = self.entry(&req.dataset_id)?;
        // Waits for an index still being built, so a dataset that cannot be read fails here.
        self.fresh_index(&e)?;
        let device = engine::resolve(&self.device)?;
        _gpu.on(device);
        let (ds, p) = (self.dataset_ref(&e), self.precision);
        crate::models::val_extended(&m, &ds, req.split, req.imgsz, req.conf, req.iou, device, p, diag)
    }

    fn labeler(&self) -> Result<&Labeler> {
        Ok(&self.labeler)
    }

    fn benches(&self) -> Result<&Benches> {
        self.benches.as_ref().ok_or_else(|| {
            Error::new(
                StatusCode::NOT_IMPLEMENTED,
                "not_supported",
                "vision benchmarks are not enabled on this store",
            )
            .hint("vision benchmarks were disabled when this store was opened")
        })
    }

    fn check_run(&self, config: &TrainConfig) -> Result<()> {
        self.run_settings(&mut config.clone(), &mut None).map(|_| ())
    }

    fn dataset_image_path(&self, id: &str, image_id: &str) -> Result<PathBuf> {
        self.entry(id)?.current()?.image_path(image_id)
    }

    fn dataset_root(&self, id: &str) -> Result<Option<PathBuf>> {
        Ok(Some(self.entry(id)?.current()?.root.clone()))
    }

    fn create_upload(&self, req: CreateUpload) -> Result<UploadCreated> {
        Uploads::check_target(&req)?;
        if let Some(existing) = req.fingerprint.as_deref().and_then(|f| self.uploaded(req.kind, f)) {
            return Ok(UploadCreated { upload: None, existing: Some(existing) });
        }
        Uploads::check(&req)?;
        Ok(UploadCreated { upload: Some(self.uploads.create(&req)?), existing: None })
    }

    fn get_upload(&self, id: &str) -> Result<Upload> {
        self.uploads.get(id)
    }

    fn upload_part(&self, id: &str, part: u32, bytes: Bytes) -> Result<Upload> {
        self.uploads.put(id, part, bytes)
    }

    fn complete_upload(&self, id: &str) -> Result<Uploaded> {
        let done = self.uploads.finish(id)?;
        let (made, content, uploaded) = match done.kind() {
            UploadKind::Dataset => {
                let d = self.adopt_dataset(&done)?;
                let content = self
                    .entry(&d.id)
                    .ok()
                    .and_then(|e| e.current().ok())
                    .map(|idx| super::uploads::dataset_content_tag(&idx.fingerprint));
                (d.id.clone(), content, Uploaded { dataset: Some(d), model: None })
            }
            UploadKind::Model => {
                let m = self.adopt_model(&done)?;
                let content = self.model(&m.id).ok().and_then(|r| super::uploads::model_content_tag(&r.path));
                (m.id.clone(), content, Uploaded { dataset: None, model: Some(m) })
            }
        };
        if let Some(fingerprint) = done.fingerprint() {
            self.uploads.remember(done.kind(), fingerprint, &made, content);
        }
        tracing::info!(upload = %id, made = %made, "upload completed");
        Ok(uploaded)
    }

    fn delete_upload(&self, id: &str) -> Result<()> {
        self.uploads.delete(id)
    }

    fn cloud_providers(&self) -> Result<Vec<CloudProvider>> {
        Ok(self.cloud.providers())
    }

    fn cloud_connections(&self) -> Result<Vec<CloudConnection>> {
        self.cloud.connections()
    }

    fn connect_cloud(&self, req: ConnectCloud) -> Result<CloudConnection> {
        self.cloud.connect(req)
    }

    fn check_cloud(&self, id: &str) -> Result<CloudConnection> {
        self.cloud.check(id)
    }

    fn disconnect_cloud(&self, id: &str) -> Result<()> {
        self.cloud.disconnect(id)
    }

    fn cloud_offers(&self, id: &str, refresh: bool) -> Result<CloudOfferList> {
        self.cloud.offers(id, refresh)
    }

    fn cloud_instances(&self) -> Result<Vec<CloudInstance>> {
        Ok(self.cloud.instances())
    }

    fn terminate_instance(&self, id: &str) -> Result<CloudInstance> {
        self.cloud.terminate(id)
    }

    fn shutdown(&self) {
        self.uploads.shutdown();
        // Cloud runs train on without this server; their threads let go of them (each logs it).
        self.cloud.shutdown();
        // Before the runs: a loop stops the run it follows.
        if let Some(benches) = &self.benches {
            benches.shutdown();
        }
        self.labeler.shutdown();
        self.runs.shutdown(Some(SHUTDOWN_WAIT));
        self.throughput.flush();
    }
}

/// Private staged copy of a checkpoint file under `<data_dir>/runs/`, removed automatically on drop.
struct StagedCheckpoint(PathBuf);

impl StagedCheckpoint {
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for StagedCheckpoint {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Copies `src` into a fresh private staging file under `<data_dir>/runs/` so admission validates the exact
/// snapshot that `Runs::register` copies into the new run folder.
fn stage_checkpoint(data_dir: &Path, src: &Path) -> Result<StagedCheckpoint> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let runs_dir = data_dir.join("runs");
    std::fs::create_dir_all(&runs_dir)
        .map_err(|e| Error::internal(format!("creating {}: {e}", runs_dir.display())))?;
    let pid = std::process::id();
    let path = runs_dir.join(format!(".ckpt-stage-{pid}-{}.folo", SEQ.fetch_add(1, Ordering::Relaxed)));
    if let Err(e) = std::fs::copy(src, &path) {
        let _ = std::fs::remove_file(&path);
        return Err(Error::io(format!("copying {} to {}: {e}", src.display(), path.display())));
    }
    Ok(StagedCheckpoint(path))
}

/// Claims `dir`, the new folder of a sample set ([`folo_data::unfinished::claim`]). Refused when another writer (such
/// as `folo dataset synth` into this path) took it first: `409 output_exists`, the folder left as it is.
pub(super) fn claim_generated(dir: &Path) -> Result<folo_data::unfinished::Claim> {
    use std::io::ErrorKind;
    folo_data::unfinished::claim(dir).map_err(|e| match e {
        folo_data::DataError::Io { source, .. }
            if matches!(source.kind(), ErrorKind::AlreadyExists | ErrorKind::DirectoryNotEmpty) =>
        {
            let e = Error::new(StatusCode::CONFLICT, "output_exists", source.to_string());
            if source.kind() == ErrorKind::AlreadyExists { e.hint(folo_data::unfinished::HINT) } else { e }
        }
        e => data_error(e, &dir.to_string_lossy()),
    })
}
