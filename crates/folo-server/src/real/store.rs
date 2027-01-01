//! [`Store`] implementation for [`RealStore`].

use std::path::{Path, PathBuf};
use std::time::Instant;

use axum::body::Bytes;
use axum::http::StatusCode;
use folo_api::{
    BenchmarkReport, BenchmarkRequest, Capabilities, CliCommand, CloudConnection, CloudInstance,
    CloudOfferList, CloudProvider, ConnectCloud, CreateUpload, Dataset, DatasetFormat, ExportResult,
    ExportSpec, GpuInfo, GpuPool, ImagePage, ImageSize, InferPrecision, InferenceProfileReport,
    InferenceProfileRequest, InferenceTask, Model, ModelEval, PredictResponse, RegisterDataset, Run,
    RunEstimate, RunLogs, RunMetrics, RunSamples, SyntheticDataset, ThroughputTable, TrainConfig, Upload,
    UploadCreated, UploadKind, Uploaded, ValReport, ValRequest,
};
use folo_core::Device;
use folo_vision::PredictConfig;

use crate::bench::Benches;
use crate::cloud;
use crate::engine::{self, engine_error};
use crate::error::{Error, Result};
use crate::index::{data_error, decode_image, read_image_with, requested_path, write_atomic};
use crate::label::Labeler;
use crate::models::require_detector;
use crate::runs::{CheckpointSnapshot, run_model_id};
use crate::store::{
    AutoBatchOptions, CloudPreemptionStatus, DynamicAxes, ImageData, ImageQuery, InferenceSpec, IssueQuery,
    LogsQuery, MAX_PREDICT_MATRIX_NMS_CANDIDATES, MetricsQuery, PredictInput, PredictPostproc, PredictSource,
    QueueMove, RunOptions, RunSseSubscription, Store, Subscription, ValDiagConfig, ValDiagnostics,
    ValExtended, Weights, WeightsFormat, check_export, check_export_axes, check_max_preempt_retries,
    check_predict_model, check_predict_postproc, check_predict_workload, check_profile_request,
    check_profile_workload, check_val_diag_config, check_val_inference_spec, clamp_predict_max_det,
    multi_view_mode, prevalidate_predict, weights_file_name,
};
use crate::tasks::PredictTask;
use crate::throughput::{InferKey, InferSample, finalize_run_estimate};
use crate::uploads::Uploads;
use crate::util::slug;

use super::datasets::Naming;
use super::models::cli_weights;
use super::training::{RunTarget, check_run_options, check_trainable, upload_fingerprint};
use super::{MAX_SYNTHETIC_IMAGES, RealStore, SHUTDOWN_WAIT, State, lock_m, read_rw, write_rw};

impl Store for RealStore {
    crate::util::delegate_methods! {
        fn is_mock(&self) -> bool => false;
        fn gpus(&self) -> Vec<GpuInfo> => engine::gpus();
        fn prepare_gpus(&self) => { engine::adapters(); };
        fn capabilities(&self) -> Option<Capabilities> => Some(engine::capabilities());
        fn gpu_pool(&self) -> Option<GpuPool> => engine::gpu_pool();
        fn data_dir(&self) -> Option<&Path> => Some(&self.data_dir);
        fn swarm_worker(&self) -> Option<&crate::SwarmWorker> => self.runs.swarm.get().map(|w| w.as_ref());
        fn estimate_run(&self, config: TrainConfig) -> Result<RunEstimate> => self.estimate_run_with_options(config, RunOptions::default());
        fn estimate_run_with_auto_batch(&self, config: TrainConfig, auto_batch: AutoBatchOptions) -> Result<RunEstimate> => self.estimate_run_with_options(config, RunOptions { auto_batch, ..Default::default() });
        fn register_dataset(&self, req: RegisterDataset) -> Result<Dataset> => self.register(req.name.map_or(Naming::Default, Naming::Given), requested_path(&req.path)?, req.format);
        fn register_dataset_tracked(&self, req: RegisterDataset) -> Result<(Dataset, Option<String>)> => self.register_tracked(req.name.map_or(Naming::Default, Naming::Given), requested_path(&req.path)?, req.format, true);
        fn get_dataset(&self, id: &str) -> Result<Dataset> => { let e = self.entry(id)?; let idx = self.fresh_index(&e)?; Ok(Self::meta(&e.reg(), Some(&idx))) };
        fn list_images(&self, id: &str, q: &ImageQuery) -> Result<ImagePage> => { let e = self.entry(id)?; Ok(self.fresh_index(&e)?.list_images(q)) };
        fn list_issues(&self, id: &str, q: &IssueQuery) -> Result<folo_api::IssuePage> => { let e = self.entry(id)?; Ok(self.fresh_index(&e)?.list_issues(q)) };
        fn delete_dataset(&self, id: &str) -> Result<()> => { let _files = write_rw(&self.files); self.unregister(id) };
        fn delete_dataset_if_unused(&self, id: &str, token: &str) -> Result<()> => self.unregister_if_unused(id, token);
        fn delete_dataset_files(&self, id: &str) -> Result<()> => self.delete_own_dataset(id);
        fn list_models(&self) -> Result<Vec<Model>> => Ok(self.all_models().into_iter().map(|m| m.model).collect());
        fn list_models_with_arch(&self) -> Result<Vec<(Model, String)>> => Ok(self.all_models().into_iter().map(|m| (m.model, m.arch_name)).collect());
        fn get_model(&self, id: &str) -> Result<Model> => Ok(self.model(id)?.model);
        fn model_arch(&self, id: &str) -> Result<String> => Ok(self.model(id)?.arch_name);
        fn get_model_with_arch(&self, id: &str) -> Result<(Model, String)> => { let m = self.model(id)?; Ok((m.model, m.arch_name)) };
        fn export_model(&self, id: &str, spec: ExportSpec) -> Result<ExportResult> => { check_export(&spec)?; self.models.export(&self.detector(id)?, spec) };
        fn export_model_with_axes(&self, id: &str, spec: ExportSpec, axes: DynamicAxes) -> Result<ExportResult> => { check_export_axes(&spec, axes)?; self.models.export_with_axes(&self.detector(id)?, spec, axes) };
        fn list_runs(&self) -> Result<Vec<Run>> => Ok(self.runs.list());
        fn create_run(&self, config: TrainConfig) -> Result<Run> => self.start_run_with_options(config, None, RunOptions::default());
        fn create_run_with_auto_batch(&self, config: TrainConfig, auto_batch: AutoBatchOptions) -> Result<Run> => self.start_run_with_options(config, None, RunOptions { auto_batch, ..Default::default() });
        fn create_run_with_options(&self, config: TrainConfig, options: RunOptions) -> Result<Run> => self.start_run_with_options(config, None, options);
        fn continue_run(&self, checkpoint: &str, config: TrainConfig) -> Result<Run> => self.continue_run_with_options(checkpoint, config, RunOptions::default());
        fn get_run(&self, id: &str) -> Result<Run> => self.runs.snapshot(id);
        fn get_run_with_preemption(&self, id: &str) -> Result<(Run, Option<CloudPreemptionStatus>)> => { let e = self.runs.get(id)?; Ok((self.runs.snapshot(id)?, self.cloud.preemption_status(&e))) };
        fn move_run(&self, id: &str, mv: QueueMove) -> Result<Run> => self.runs.move_queued(id, mv);
        fn stop_run(&self, id: &str) -> Result<Run> => self.runs.stop(id);
        fn run_metrics(&self, id: &str, q: &MetricsQuery) -> Result<RunMetrics> => self.runs.metrics(id, q);
        fn run_samples(&self, id: &str, epoch: Option<u32>) -> Result<RunSamples> => self.samples(id, epoch);
        fn run_logs(&self, id: &str, q: &LogsQuery) -> Result<RunLogs> => self.runs.logs(id, q);
        fn subscribe(&self, id: &str) -> Result<Subscription> => self.runs.subscribe(id);
        fn subscribe_sse(&self, id: &str) -> Result<RunSseSubscription> => self.runs.subscribe_sse(id);
        fn predict(&self, input: PredictInput) -> Result<PredictResponse> => { let spec = InferenceSpec::legacy_predict(&input, PredictPostproc::default()); self.predict_with_spec(input, spec) };
        fn predict_with_postproc(&self, input: PredictInput, postproc: PredictPostproc) -> Result<PredictResponse> => { check_predict_postproc(&postproc)?; let spec = InferenceSpec::legacy_predict(&input, postproc); self.predict_with_spec(input, spec) };
        fn val(&self, req: ValRequest) -> Result<ValReport> => self.val_extended(req, None).map(|v| v.report);
        fn val_with_diagnostics(&self, req: ValRequest, diag: Option<ValDiagConfig>) -> Result<(ValReport, Option<ValDiagnostics>)> => self.val_extended(req, diag).map(|v| (v.report, v.diagnostics));
        fn val_extended(&self, req: ValRequest, diag: Option<ValDiagConfig>) -> Result<ValExtended> => { let spec = InferenceSpec::legacy_val(&req); self.val_with_spec(req, diag, spec) };
        fn labeler(&self) -> Result<&Labeler> => Ok(&self.labeler);
        fn worlds(&self) -> Result<&dyn crate::world::WorldStore> => Ok(&self.worlds);
        fn rl(&self) -> Result<&dyn crate::rl::RlStore> => Ok(&self.rl);
        fn check_run(&self, config: &TrainConfig) -> Result<()> => self.run_settings(&mut config.clone(), &mut None).map(|_| ());
        fn dataset_image_path(&self, id: &str, image_id: &str) -> Result<PathBuf> => self.entry(id)?.current()?.image_path(image_id);
        fn dataset_root(&self, id: &str) -> Result<Option<PathBuf>> => Ok(Some(self.entry(id)?.current()?.root.clone()));
        fn get_upload(&self, id: &str) -> Result<Upload> => self.uploads.get(id);
        fn upload_part(&self, id: &str, part: u32, bytes: Bytes) -> Result<Upload> => self.uploads.put(id, part, bytes);
        fn delete_upload(&self, id: &str) -> Result<()> => self.uploads.delete(id);
        fn cloud_providers(&self) -> Result<Vec<CloudProvider>> => Ok(self.cloud.providers());
        fn cloud_connections(&self) -> Result<Vec<CloudConnection>> => self.cloud.connections();
        fn connect_cloud(&self, req: ConnectCloud) -> Result<CloudConnection> => self.cloud.connect(req);
        fn check_cloud(&self, id: &str) -> Result<CloudConnection> => self.cloud.check(id);
        fn disconnect_cloud(&self, id: &str) -> Result<()> => self.cloud.disconnect(id);
        fn cloud_offers(&self, id: &str, refresh: bool) -> Result<CloudOfferList> => self.cloud.offers(id, refresh);
        fn cloud_instances(&self) -> Result<Vec<CloudInstance>> => Ok(self.cloud.instances());
        fn terminate_instance(&self, id: &str) -> Result<CloudInstance> => self.cloud.terminate(id);
    }

    fn features(&self) -> &'static [&'static str] {
        &[
            folo_api::FEATURE_UPLOADS,
            folo_api::FEATURE_RUN_CURSORS,
            folo_api::FEATURE_RUN_CHECKPOINT,
            folo_api::FEATURE_CLOUD,
            folo_api::FEATURE_COLAB_SWARM,
            folo_api::FEATURE_WORLD_MODELS,
            folo_api::FEATURE_WORLD_RL,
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

    fn estimate_run_with_options(
        &self,
        mut config: TrainConfig,
        mut options: RunOptions,
    ) -> Result<RunEstimate> {
        check_run_options(&options, config.compute.is_some(), false)?;
        let e = self.entry(&config.dataset_id)?;
        let idx = self.fresh_index(&e)?;
        check_trainable(&idx, &config)?;
        let (weights, target) = self.run_settings(&mut config, &mut options.arch)?;
        let check =
            crate::engine::train_config_from_api(&config, options.arch.as_deref()).map_err(engine_error)?;
        let (device, cloud) = match target {
            RunTarget::Cloud(c) => (cloud::estimate_device(&c.2), Some((c.2, c.0.max_hours))),
            RunTarget::Local(device) => (engine::device_id(device), None),
        };
        let (train, val) = (idx.splits.train, idx.splits.val);
        let reg = e.reg();
        let cli = crate::cli::train_command(
            &config,
            &reg.path,
            reg.format,
            weights.as_ref().map(cli_weights).as_deref(),
        );
        let cli = crate::cli::with_arch(cli, options.arch.as_deref());
        let cli = crate::cli::with_auto_batch(
            cli,
            &config,
            options.auto_batch.enabled.then_some(options.auto_batch),
        );
        Ok(finalize_run_estimate(
            &self.throughput,
            device,
            &config,
            &options,
            check.augment.close_mosaic_epochs(config.epochs),
            train,
            val,
            cli,
            cloud.as_ref().map(|(offer, h)| (offer, *h)),
        ))
    }

    fn run_cli(&self, id: &str) -> Result<CliCommand> {
        let e = self.runs.get(id)?;
        let config = e.run().config;
        if config.compute.as_ref().is_some_and(|c| c.swarm_size > 1) && e.started_from_checkpoint() {
            return Err(Error::new(
                StatusCode::BAD_REQUEST,
                "invalid_config",
                "folo train --cloud cannot continue a checkpoint. Use the run API with checkpoint instead.",
            ));
        }
        let dir = e.dir();
        let weights = match (&config.weights, e.weights()) {
            (Some(w), _) if folo_api::weights::find(w).is_some() => Some(w.clone()),
            (_, Some(p)) => Some(folo_api::json::path(&p)),
            _ => None,
        };
        let ds = e.dataset();
        let arch = crate::cli::recorded_arch(dir).or_else(|| e.arch_override());
        let persisted_auto = e.auto_batch();
        let auto_batch =
            crate::cli::recorded_auto_batch(dir).or_else(|| persisted_auto.enabled.then_some(persisted_auto));
        let cmd = crate::cli::run_command(
            &config,
            dir,
            &ds.path,
            ds.format,
            weights.as_deref(),
            arch.as_deref(),
            auto_batch,
        )?;
        let mut cmd = crate::cli::with_swarm_options(cmd, &config, arch.as_deref(), e.max_preempt_retries())?;
        let start = match &config.weights {
            Some(id) if config.compute.as_ref().is_some_and(|c| c.swarm_size > 1) => {
                Some(crate::cli::Start::Model(id, self.model(id).ok().map(|m| m.path)))
            }
            _ => weights.as_deref().map(crate::cli::Start::Local),
        };
        cmd.warning = crate::cli::files_warning(dir, start, self.models.published_dir(), &self.digests);
        Ok(cmd)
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
        self.registry_loaded()?;
        let list = read_rw(&self.entries).list.clone();
        Ok(list
            .iter()
            .map(|e| {
                let idx = match &lock_m(&e.slot).state {
                    State::Ready(i) => Some(i.clone()),
                    _ => None,
                };
                Dataset { stats: None, revision: None, ..Self::meta(&e.reg(), idx.as_deref()) }
            })
            .collect())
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
            small_fraction: 0.05,
            ..Default::default()
        };
        self.registry_loaded()?;
        let dir = self.claim_dataset_dir(&slug(&req.name, "synthetic"))?;
        let claim = claim_generated(&dir)?;
        let t0 = Instant::now();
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
        self.register(Naming::Unique(req.name.trim().to_string()), path, DatasetFormat::Yolo).inspect_err(
            |_| {
                let _ = std::fs::remove_dir_all(&dir);
            },
        )
    }

    fn image(&self, id: &str, image_id: &str, thumb: Option<u32>) -> Result<ImageData> {
        let e = self.entry(id)?;
        let path = e.current()?.image_path(image_id)?;
        let write_thumb = |file: &Path, bytes: &[u8]| {
            e.write_cache(|| {
                if let Err(err) = write_atomic(file, bytes) {
                    tracing::warn!("caching thumbnail {}: {err}", file.display());
                }
            })
        };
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
            if let Some(bytes) = lock_m(&self.thumbs).get(&key) {
                return Ok(ImageData { content_type: "image/jpeg", bytes, immutable: false });
            }
            let cache = self.thumbs_dir(id);
            let data = read_image_with(&path, Some(side), Some(&cache), write_thumb)?;
            if let Ok(after) = std::fs::metadata(&path)
                && super::thumbs::ImageStamp::from_metadata(&after) == key.stamp
            {
                let deleted = lock_m(&e.deleted);
                if !*deleted {
                    lock_m(&self.thumbs).insert(key, data.bytes.clone());
                }
            }
            return Ok(data);
        }
        let cache = thumb.map(|_| self.thumbs_dir(id));
        read_image_with(&path, thumb, cache.as_deref(), write_thumb)
    }

    fn model_eval(&self, id: &str) -> Result<ModelEval> {
        let _gpu = self.idle.using();
        let m = self.detector(id)?;
        let (ds, key) = self.eval_dataset(&m)?;
        let device = engine::resolve(&self.device)?;
        _gpu.on(device);
        self.models.eval(&m, &ds, key.as_deref(), device)
    }

    fn model_weights(&self, id: &str, format: WeightsFormat) -> Result<Weights> {
        let m = self.model(id)?;
        let name = weights_file_name(&m.model.name, format);
        match format {
            WeightsFormat::Stored => Weights::open(&m.path, id, name),
            WeightsFormat::F16 | WeightsFormat::Onnx(_) => {
                require_detector(&m.model)?;
                let (path, file) = self.models.derived_weights(&m, format)?;
                Weights::from_file(file, &path, id, name)
            }
        }
    }

    fn continue_run_with_options(
        &self,
        checkpoint: &str,
        config: TrainConfig,
        options: RunOptions,
    ) -> Result<Run> {
        check_max_preempt_retries(options.max_preempt_retries, config.compute.is_some())?;
        if config.weights.is_some() {
            return Err(Error::new(
                StatusCode::BAD_REQUEST,
                "invalid_body",
                "checkpoint and weights cannot be combined: the checkpoint holds the weights",
            ));
        }
        let m = self.detector(checkpoint)?;
        let staged = stage_checkpoint(&self.data_dir, &m.path)?;
        let file = engine::read_model_file(&staged.0)?;
        let ckpt = crate::runs::validate_checkpoint(&file, checkpoint, &m.model.name, None)?;
        let size = self
            .swarm_worker()
            .and_then(crate::SwarmWorker::size)
            .unwrap_or_else(|| config.compute.as_ref().map_or(1, |c| c.swarm_size as usize));
        folo_vision::train::swarm::check_resume(&file.checkpoint().expect("validated").train, size)
            .map_err(engine_error)?;
        let snapshot =
            CheckpointSnapshot { staged: &staged.0, origin: &m.path, epochs: ckpt.epochs, best: ckpt.best };
        self.start_run_with_options(
            config,
            Some(snapshot),
            RunOptions {
                auto_batch: ckpt.auto_batch,
                arch: ckpt.arch,
                max_preempt_retries: options.max_preempt_retries,
            },
        )
    }

    fn resume_run(&self, id: &str, fields: &serde_json::Map<String, serde_json::Value>) -> Result<Run> {
        let _files = read_rw(&self.files);
        let (entry, wanted, max_preempt_retries) = self.runs.resume_config(id, fields)?;
        let Some(compute) = wanted.compute.clone() else { return self.runs.resume(&entry, wanted) };
        if entry.auto_batch().enabled {
            return Err(Error::new(
                StatusCode::BAD_REQUEST,
                "invalid_config",
                "auto_batch is not supported for cloud runs yet (resume this run locally, or start a new cloud run with an explicit integer `batch`)",
            ));
        }
        cloud::check_device(&wanted)?;
        let (connected, offer) = self.cloud.target(&compute)?;
        let ds = entry.dataset();
        let fingerprint = self
            .entry(&ds.id)
            .and_then(|e| self.fresh_index(&e))
            .ok()
            .map(|idx| upload_fingerprint(ds.format, &idx));
        self.runs.resume_cloud(
            &entry,
            wanted,
            cloud::run_cloud(&compute, &connected, offer),
            max_preempt_retries,
        )?;
        self.start_cloud(entry, connected, fingerprint)
    }

    fn delete_run(&self, id: &str) -> Result<()> {
        let dir = self.runs.delete(id)?;
        for (last, f) in [(false, "best.folo"), (true, "last.folo")] {
            self.predictors.forget(&dir.join("weights").join(f));
            let model = run_model_id(id, last);
            let _ = std::fs::remove_file(self.data_dir.join("cache/eval").join(format!("{model}.json")));
            self.models.forget_weights(&model);
        }
        Ok(())
    }

    fn predict_with_spec(&self, input: PredictInput, spec: InferenceSpec) -> Result<PredictResponse> {
        prevalidate_predict(&input, &spec)?;
        let _gpu = self.idle.using();
        let path = match &input.source {
            PredictSource::Dataset { dataset_id, image_id } => {
                Some(self.entry(dataset_id)?.current()?.image_path(image_id)?)
            }
            PredictSource::Upload(_) => None,
        };
        let m = self.model(&input.model_id)?;
        let task = PredictTask::of(&m.model)?;
        check_predict_model(&m.model, &input, &spec)?;
        let classes = input.output.class_ids(&m.model.classes)?;
        let agnostic = input.output.agnostic_nms.unwrap_or(false);
        check_predict_workload(&input.options, m.model.imgsz, None)?;
        let device = engine::resolve(&self.device)?;
        _gpu.on(device);
        let (activity, idle, t0) = (self.runs.activity(), !self.runs.busy(), Instant::now());
        let threads = _gpu.decode_threads(device, !idle);
        let decoded = match (&input.source, &path) {
            (PredictSource::Upload(bytes), _) => self.images.decode(bytes, threads).map_err(|err| {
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
            (_, Some(p)) => decode_image(p)?.into(),
            _ => unreachable!("dataset sources have a path"),
        };
        let decode_ms = t0.elapsed().as_secs_f64() * 1e3;
        check_predict_workload(&input.options, m.model.imgsz, Some((decoded.width, decoded.height)))?;
        let loaded = self.predictors.get(&m.path, task, device, self.precision)?;
        let mut guard = loaded.lock().unwrap();
        let warm = guard.warm;
        if task.is_some() {
            let mut done = guard.model.task()?.predict(&decoded, &input, &spec)?;
            guard.warm = true;
            done.timing.preprocess_ms += decode_ms;
            done.timing.total_ms += decode_ms;
            return Ok(PredictResponse { model_id: m.model.id, cold: !warm, ..done });
        }
        let mut options = input.options;
        if let Some(tile) = &mut options.tile {
            tile.class_agnostic |= agnostic;
        }
        if let Some(tta) = &mut options.tta {
            tta.class_agnostic |= agnostic;
        }
        let p = guard.model.detector()?;
        let ov = spec.to_preset_overrides(None, multi_view_mode(&options));
        let resolved = folo_vision::preset::resolve_inference(
            &p.detector().checkpoint_profile(),
            spec.effective_preset(),
            InferenceTask::Predict,
            &ov,
        )
        .and_then(|r| r.with_model_tables(p.detector()))
        .map_err(engine_error)?;
        let final_max_det = clamp_predict_max_det(&mut options, resolved.max_det);
        p.apply_resolved(&resolved).map_err(engine_error)?;
        if classes.is_some() || agnostic {
            let cfg = PredictConfig { classes, agnostic, ..p.config().clone() };
            p.set_config(cfg).map_err(engine_error)?;
        }
        p.set_per_class_conf(input.per_class_conf).map_err(engine_error)?;
        p.set_conf_inclusive(input.conf_inclusive);
        let is_matrix = resolved.nms_kind.is_matrix();
        p.set_max_nms(is_matrix.then_some(MAX_PREDICT_MATRIX_NMS_CANDIDATES));
        check_predict_workload(&options, p.imgsz(), Some((decoded.width, decoded.height)))?;
        let mut pred = if options.tile.is_some() || options.tta.is_some() {
            p.predict_with_options(&decoded, &options).map_err(engine_error)?
        } else {
            p.predict(&decoded).map_err(engine_error)?
        };
        pred.detections.truncate(final_max_det);
        let mut timing = pred.timing.to_api();
        timing.preprocess_ms += decode_ms;
        timing.total_ms += decode_ms;
        if options.tile.is_none()
            && options.tta.is_none()
            && !resolved.refine_edges
            && warm
            && idle
            && !self.runs.busy()
            && self.runs.activity() == activity
            && !m.arch_name.starts_with("folo2-")
        {
            self.throughput.record_infer(InferSample {
                key: InferKey {
                    device: engine::device_id(p.device()),
                    arch: m.model.arch,
                    imgsz: p.imgsz(),
                    precision: match p.precision() {
                        folo_vision::Precision::F16 => InferPrecision::F16,
                        _ => InferPrecision::F32,
                    },
                    tensor_cores: engine::tensor_cores_on(p.device()),
                },
                total_ms: timing.total_ms,
                inference_ms: timing.inference_ms,
            });
        }
        let mut effective = resolved.to_api();
        effective.max_det = final_max_det as u32;
        let done = PredictResponse {
            model_id: m.model.id.clone(),
            image: ImageSize { width: pred.width, height: pred.height },
            boxes: pred.scored_boxes(p.classes()),
            timing,
            device: p.device().to_string(),
            cold: !warm,
            effective: Some(Box::new(effective)),
            ..Default::default()
        };
        guard.warm = true;
        Ok(done)
    }

    fn profile_model(&self, id: &str, req: InferenceProfileRequest) -> Result<InferenceProfileReport> {
        check_profile_request(&req)?;
        let _gpu = self.idle.using();
        let m = self.detector(id)?;
        let device = engine::resolve(&self.device)?;
        check_profile_workload(m.model.imgsz, !device.is_cpu(), &req)?;
        let probe_path = match (&req.dataset_id, &req.image_id) {
            (Some(ds), Some(im)) => Some(self.entry(ds)?.current()?.image_path(im)?),
            _ => None,
        };
        _gpu.on(device);
        let _gate = self.runs.probe_gate()?;
        let probe = probe_path.as_deref().map(decode_image).transpose()?;
        let loaded = self.predictors.get(&m.path, None, device, self.precision)?;
        let mut guard = loaded.lock().unwrap();
        let report = crate::models::profile_predictor_for_api(
            guard.model.detector()?,
            &m.model.id,
            probe.as_ref(),
            &req,
        )?;
        guard.warm = true;
        Ok(report)
    }

    fn val_with_spec(
        &self,
        req: ValRequest,
        diag: Option<ValDiagConfig>,
        spec: InferenceSpec,
    ) -> Result<ValExtended> {
        crate::models::check_val_params(
            req.imgsz,
            spec.conf.unwrap_or(req.conf),
            spec.iou.unwrap_or(req.iou),
        )?;
        check_val_inference_spec(&spec)?;
        if let Some(d) = &diag {
            check_val_diag_config(d)?;
        }
        let _gpu = self.idle.using();
        let m = self.detector(&req.model_id)?;
        let e = self.entry(&req.dataset_id)?;
        self.fresh_index(&e)?;
        let device = engine::resolve(&self.device)?;
        _gpu.on(device);
        let (ds, p) = (self.dataset_ref(&e), self.precision);
        crate::models::val_with_spec(&m, &ds, req.split, req.imgsz, spec, device, p, diag)
    }

    fn ready(&self) -> Result<()> {
        self.registry_loaded()?;
        std::fs::read_dir(&self.data_dir).map_err(|e| Error::io_at("reading", &self.data_dir, e))?;
        RealStore::check_layout(&self.data_dir).map_err(Error::io)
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

    fn create_upload(&self, req: CreateUpload) -> Result<UploadCreated> {
        Uploads::check_target(&req)?;
        if let Some(existing) = req.fingerprint.as_deref().and_then(|f| self.uploaded(req.kind, f)) {
            return Ok(UploadCreated { upload: None, existing: Some(existing) });
        }
        Uploads::check(&req)?;
        Ok(UploadCreated { upload: Some(self.uploads.create(&req)?), existing: None })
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
                (d.id.clone(), content, Uploaded { dataset: Some(d), model: None, world_dataset: None })
            }
            UploadKind::Model => {
                let m = self.adopt_model(&done)?;
                let content = self.model(&m.id).ok().and_then(|r| super::uploads::model_content_tag(&r.path));
                (m.id.clone(), content, Uploaded { dataset: None, model: Some(m), world_dataset: None })
            }
            UploadKind::WorldDataset => {
                let wd = self.adopt_world_dataset(&done)?;
                let content = super::uploads::world_dataset_content_tag(Path::new(&wd.path));
                (wd.id.clone(), content, Uploaded { dataset: None, model: None, world_dataset: Some(wd) })
            }
        };
        if let Some(fingerprint) = done.fingerprint() {
            self.uploads.remember(done.kind(), fingerprint, &made, content);
        }
        tracing::info!(upload = %id, made = %made, "upload completed");
        Ok(uploaded)
    }

    fn shutdown(&self) {
        self.uploads.shutdown();
        self.cloud.shutdown();
        if let Some(benches) = &self.benches {
            benches.shutdown();
        }
        self.labeler.shutdown();
        self.rl.shutdown(Some(SHUTDOWN_WAIT));
        self.worlds.shutdown(Some(SHUTDOWN_WAIT));
        self.runs.shutdown(Some(SHUTDOWN_WAIT));
        self.throughput.flush();
    }
}

struct StagedCheckpoint(PathBuf);
impl Drop for StagedCheckpoint {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn stage_checkpoint(data_dir: &Path, src: &Path) -> Result<StagedCheckpoint> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let runs_dir = data_dir.join("runs");
    std::fs::create_dir_all(&runs_dir)
        .map_err(|e| Error::internal(format!("creating {}: {e}", runs_dir.display())))?;
    let path = runs_dir.join(format!(
        ".ckpt-stage-{}-{}.folo",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    if let Err(e) = std::fs::copy(src, &path) {
        let _ = std::fs::remove_file(&path);
        return Err(Error::io(format!("copying {} to {}: {e}", src.display(), path.display())));
    }
    Ok(StagedCheckpoint(path))
}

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
