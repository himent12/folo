//! Worker execution of one run: building the trainer and recording throughput samples.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use folo_api::{Epoch, LogLevel, PhaseKind, RunEvent, RunStatus, TrainConfig};
use folo_data::{Dataset as _, Split};
use folo_vision::train::ResumeOverrides;
use folo_vision::{TrainData, TrainOptions, Trainer};

use crate::engine;
use crate::throughput::{Throughput, TrainKey, TrainSample};

use super::{DatasetRef, EpochHold, HoldHook, Measure, RunEntry, data_format};

impl Measure {
    fn mosaic_in(&self, e: u32) -> bool {
        self.mosaic && e + self.close_mosaic_epochs <= self.epochs
    }

    pub(super) fn epoch(&mut self, e: &Epoch) {
        let step = self.last_step.take().filter(|s| {
            s.epoch == e.epoch && s.step == e.epoch as u64 * s.steps_per_epoch && s.imgs_per_s > 0.0
        });
        let Some((first, first_s)) = self.first else {
            self.first = Some((e.epoch, e.duration_s));
            return;
        };
        let Some(s) = step else { return };
        let ips = s.imgs_per_s as f64;
        let val_s = e.duration_s - self.train_images as f64 / ips;
        let mosaic = self.mosaic_in(e.epoch);
        self.throughput.record_train(TrainSample {
            key: self.key.clone(),
            phase: if mosaic { PhaseKind::Mosaic } else { PhaseKind::CloseMosaic },
            train_imgs_per_s: Some(ips),
            val_imgs_per_s: (val_s > 0.01).then_some(self.val_images as f64 / val_s),
            startup_s: (first + 1 == e.epoch && mosaic == self.mosaic_in(first))
                .then_some(first_s - e.duration_s),
            peak_vram_bytes: folo_gpu::context_for(self.device).map(|c| c.pool_stats().peak_live_bytes),
            probe: false,
        });
    }
}

pub(super) fn execute(
    e: &Arc<RunEntry>,
    throughput: &Arc<Throughput>,
    hold: &Arc<EpochHold>,
    worker: Option<&Arc<crate::SwarmWorker>>,
) {
    let (config, dataset, weights, auto_batch, arch_override) = {
        let st = e.state.lock().unwrap();
        (
            st.file.run.config.clone(),
            st.file.dataset.clone(),
            st.file.weights.clone(),
            st.file.auto_batch,
            st.file.arch_override.clone(),
        )
    };
    let mut trainer = match build(
        e,
        &config,
        &dataset,
        weights,
        auto_batch,
        arch_override,
        hold,
        worker,
        e.stop.clone(),
        None,
    ) {
        Ok(t) => t,
        Err((code, msg)) => {
            if let Ok(device) = engine::resolve(&config.device) {
                engine::release_gpu_memory(device);
            }
            e.log(LogLevel::Error, msg.clone());
            e.state.lock().unwrap().outcome = Some((RunStatus::Failed, Some(msg), Some(code)));
            return;
        }
    };
    let actual_batch = trainer.config().batch as u32;
    let device = trainer.device();
    {
        let mut st = e.state.lock().unwrap();
        st.file.run.steps_per_epoch = trainer.batches_per_epoch() as u64;
        st.file.run.device = engine::describe(device);
        st.file.run.resolved = Some(trainer.resolved_train());
        e.persist(&st);
    }
    if let Some(c) = folo_gpu::context_for(device) {
        c.reset_peak_memory();
    }
    let rc = trainer.run_config();
    let count = |k: &str| rc[k].as_u64().unwrap_or(0);
    let (train_images, val_images) = (count("train_images"), count("val_images"));
    if e.arch_override().is_none() && worker.is_none() {
        *e.measure.lock().unwrap() = Some(Measure {
            throughput: throughput.clone(),
            key: TrainKey {
                device: engine::device_id(device),
                arch: config.arch,
                imgsz: config.imgsz,
                batch: actual_batch,
                amp: config.amp,
            },
            train_images,
            val_images: if val_images == 0 { train_images } else { val_images },
            epochs: config.epochs,
            mosaic: config.augment.mosaic > 0.0,
            close_mosaic_epochs: count("close_mosaic_epochs") as u32,
            device,
            first: None,
            last_step: None,
        });
    }
    if let Err(err) = trainer.run() {
        tracing::warn!(run = %e.id, "training failed: {err}");
    }
    drop(trainer);
    engine::release_gpu_memory(device);
}

/// Hash the canonical upload stream, including split order, labels and image
/// bytes. No archive or additional dataset copy is retained on the controller.
pub(crate) fn pack_digest(
    ds: &folo_data::LoadedDataset,
    out: &mut dyn std::io::Write,
    stopped: impl Fn() -> bool,
) -> std::io::Result<[u8; 32]> {
    use sha2::{Digest, Sha256};
    struct Tee<'a> {
        out: &'a mut dyn std::io::Write,
        hash: Sha256,
        stopped: &'a dyn Fn() -> bool,
    }
    impl std::io::Write for Tee<'_> {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            if (self.stopped)() {
                return Err(std::io::Error::other("dataset verification stopped"));
            }
            self.out.write_all(bytes)?;
            self.hash.update(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            self.out.flush()
        }
    }
    let mut tee = Tee { out, hash: Sha256::new(), stopped: &stopped };
    folo_data::pack::pack(ds, &mut tee).map_err(std::io::Error::other)?;
    Ok(tee.hash.finalize().into())
}

/// Local leader of a hybrid run. Its stop flag belongs to this attempt, so
/// interrupting a lost peer does not latch a user stop across checkpoint retries.
pub(crate) fn hybrid_trainer(
    e: &Arc<RunEntry>,
    worker: &Arc<crate::SwarmWorker>,
    device: &str,
    stop: Arc<std::sync::atomic::AtomicBool>,
    digest: [u8; 32],
) -> std::result::Result<Trainer, (String, String)> {
    let mut config = e.run().config;
    config.compute = None;
    config.device = device.into();
    build(
        e,
        &config,
        &e.dataset(),
        e.weights(),
        e.auto_batch(),
        e.arch_override(),
        &Arc::default(),
        Some(worker),
        stop,
        Some(digest),
    )
    .inspect_err(|_| {
        if let Ok(gpu) = engine::resolve(device) {
            engine::release_gpu_memory(gpu);
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn build(
    e: &Arc<RunEntry>,
    config: &TrainConfig,
    dataset: &DatasetRef,
    weights: Option<PathBuf>,
    auto_batch: crate::store::AutoBatchOptions,
    arch_override: Option<String>,
    hold: &Arc<EpochHold>,
    worker: Option<&Arc<crate::SwarmWorker>>,
    stop: Arc<std::sync::atomic::AtomicBool>,
    hybrid_digest: Option<[u8; 32]>,
) -> std::result::Result<Trainer, (String, String)> {
    let device =
        engine::resolve(&config.device).map_err(|err| (err.body.code.to_string(), err.body.message))?;
    let opts = folo_data::OpenOptions { format: data_format(dataset.format), verify_images: true };
    let format = opts.format;
    let ds = folo_data::open_with(Path::new(&dataset.path), &opts)
        .map_err(|err| ("data_error".to_string(), format!("opening the dataset {}: {err}", dataset.path)))?;
    if ds.train.is_empty() {
        return Err(("invalid_dataset".into(), "the dataset has no training images".into()));
    }
    if let Some(expected) = hybrid_digest {
        let actual =
            pack_digest(&ds, &mut std::io::sink(), || stop.load(std::sync::atomic::Ordering::Relaxed))
                .map_err(|e| ("data_error".into(), format!("checking the hybrid dataset: {e}")))?;
        if actual != expected {
            return Err((
                "data_error".into(),
                "the dataset changed during hybrid setup. Retry with a stable dataset".into(),
            ));
        }
    }
    let data = TrainData {
        train: Arc::new(ds.split(Split::Train).clone()),
        val: Arc::new(ds.split(Split::Val).clone()),
        classes: ds.classes.clone(),
    };
    let (sink, hold) = (e.clone(), hold.clone());
    let opts = TrainOptions {
        swarm: worker
            .map(|w| w.join(&config.name, ds.train.len()))
            .transpose()
            .map_err(|err| (err.code().to_string(), err.summary()))?,
        run_dir: Some(e.dir.clone()),
        events: Some(Box::new(move |ev: &RunEvent| sink.on_event(ev))),
        after_epoch: Some(Box::new(HoldHook(hold))),
        stop,
        weights,
        warnings: ds.report.left_out_warning().into_iter().collect(),
        ..TrainOptions::default()
    };
    let last = e.dir.join("weights").join("last.folo");
    let t = if last.is_file() {
        Trainer::resume(
            &last,
            data,
            opts,
            ResumeOverrides {
                workers: None,
                device: Some(device.to_string()),
                data_format: Some(format),
                ..ResumeOverrides::default()
            },
        )
    } else {
        let mut cfg = crate::engine::train_config_from_api(config, arch_override.as_deref())
            .map_err(|err| (err.code().to_string(), err.summary()))?;
        (cfg.device, cfg.dataset, cfg.data_format) = (device.to_string(), dataset.id.clone(), format);
        if auto_batch.enabled {
            cfg.auto_batch = true;
            if let Some(target) = auto_batch.target_utilization {
                cfg.auto_batch_target = target;
            }
        }
        Trainer::new(cfg, data, opts)
    };
    t.map_err(|err| (err.code().to_string(), err.summary()))
}
