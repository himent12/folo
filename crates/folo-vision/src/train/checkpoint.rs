//! Checkpoints: [`Trainer::save_checkpoint`], host snapshots, and batched device-to-host downloads.

use std::collections::BTreeMap;
use std::path::Path;

use folo_api::LogLevel;
use folo_core::Device;
use folo_core::rng::Rng;
use folo_nn::io::{
    CheckpointParts, FileContents, FileKind, FileMetadata, Metrics, ModelFile, Namespace, RngState,
};
use folo_nn::{EmaState, Module};

use super::{
    AMP_KEY, CLOSE_MOSAIC_KEY, DATA_CRC_KEY, EMA_CRC_KEY, NONFINITE_STREAK_KEY, SOURCES_KEY, STEP_KEY,
    TRAIN_IMAGES_KEY, Trainer, WIOU_IOU_MEAN_KEY, WIOU_IOU_MEAN_O2O_KEY, f32_decimal, rfc3339_now,
};
use crate::error::{Error, Result};
use crate::loss::BoxLossKind;

/// Opens the checkpoint that a run continues from, and compares its checksum if it has one. If its content is unreadable
/// or not what was written, the error names the file, and says what to do about a damaged one. That is part of the
/// message because the server shows a failed run's message only.
pub fn open_checkpoint(path: &Path) -> Result<ModelFile> {
    let file = open_unchecked(path)?;
    check_data(path, &file)?;
    Ok(file)
}

/// [`open_checkpoint`] without the checksum, for the workers of a local swarm, which has compared it before.
pub(super) fn open_unchecked(path: &Path) -> Result<ModelFile> {
    use folo_nn::Error::{Format, Load, Metadata};
    let shown = || folo_api::json::path(path);
    let damaged = |reason: String| {
        let file = shown();
        Load(format!(
            "{file} is damaged, incomplete or not a checkpoint; if it was copied here, copy it again ({reason})"
        ))
    };
    let file = ModelFile::open(path).map_err(|e| match e {
        Format(_) => damaged(e.to_string()),
        Load(reason) => damaged(reason),
        // An intact file of a newer format or another task also ends here, and a new copy would not help.
        Metadata(reason) => Metadata(format!("{}: {reason}", shown())),
        e => e,
    })?;
    Ok(file)
}

/// Writes a checkpoint atomically, with its checksums. [`check_data`] compares the one of the whole file.
pub(super) fn write_checkpoint(path: &Path, (map, tensors): &mut FileContents) -> Result<()> {
    let train = map.get_mut("folo.train").expect("a checkpoint has folo.train");
    let mut json: serde_json::Value = serde_json::from_str(train).expect("folo.train is JSON");
    json[DATA_CRC_KEY] = folo_nn::io::safetensors::data_crc32(tensors)?.into();
    let ema: Vec<_> = tensors.iter().filter(|(name, _)| name.starts_with("ema.")).cloned().collect();
    if !ema.is_empty() {
        json[EMA_CRC_KEY] = folo_nn::io::safetensors::data_crc32(&ema)?.into();
    }
    *train = json.to_string();
    Ok(folo_nn::io::safetensors::write_file(path, Some(map), tensors)?)
}

/// Whether the tensors of a checkpoint are the ones that were written. `None` if the file has no checksum.
fn intact(file: &ModelFile) -> Option<bool> {
    let written = file.checkpoint()?.train.get(DATA_CRC_KEY)?.as_u64()?;
    Some(written == u64::from(file.data_crc32()))
}

/// Refuses a checkpoint whose tensors are not the ones that were written. Zeros or parts of another file leave the
/// container readable, and the run would train on with them.
fn check_data(path: &Path, file: &ModelFile) -> Result<()> {
    if intact(file) != Some(false) {
        return Ok(());
    }
    // A hard link to the damaged file fails in the same way, so this names only another, whole file.
    let best = ModelFile::open(path.with_file_name("best.folo")).ok().filter(|f| intact(f) == Some(true));
    let best = best.and_then(|f| Some(f.checkpoint()?.epoch)).map_or_else(String::new, |epoch| {
        format!(", or resume from best.folo next to it, which is intact and ends with epoch {epoch}")
    });
    let ema = file.checkpoint().and_then(|c| c.train.get(EMA_CRC_KEY)?.as_u64());
    // --weights alone would take the trained weights, which may be the damaged part.
    let fresh = if ema.is_some() && ema == file.ema_crc32().map(u64::from) {
        "The averaged weights in the refused file are whole, so a new run can start from them with --weights and --set \
         transfer_load_ema=true"
    } else {
        "If it was changed on purpose, start a new run from it with --weights"
    };
    Err(Error::Nn(folo_nn::Error::Load(format!(
        "{} does not match its checksum: it is damaged, or another tool changed it. If it was copied here, copy it \
         again{best}. {fresh}",
        folo_api::json::path(path)
    ))))
}

impl Trainer {
    /// Write the complete training state (FORMAT.md checkpoint) to `path`, atomically, at an epoch boundary.
    pub fn save_checkpoint(&self, path: impl AsRef<Path>) -> Result<()> {
        write_checkpoint(path.as_ref(), &mut self.checkpoint_snapshot()?)
    }

    pub(super) fn checkpoint_snapshot(&self) -> Result<FileContents> {
        config_error_if!(
            !self.at_boundary,
            "a checkpoint can only be written at an epoch boundary; this run stopped inside epoch {}",
            self.epoch + 1
        );
        let mut meta = self.model.metadata()?;
        meta.metrics = self.best_metrics.as_ref().map(|m| Metrics {
            map50: m.map50 as f64,
            map50_95: m.map50_95 as f64,
            precision: m.precision as f64,
            recall: m.recall as f64,
            best_f1_conf: m.best_f1_conf.map(f32_decimal),
        });
        meta.created = Some(rfc3339_now());
        meta.extra = self.extra_meta.clone();
        meta.extra.insert(NONFINITE_STREAK_KEY.into(), self.consecutive_bad.to_string());
        if let Some(s) = &self.scaler {
            meta.extra.insert(AMP_KEY.into(), s.to_json());
        }
        if self.loss_cfg.box_loss == BoxLossKind::WiouV3 {
            meta.extra.insert(WIOU_IOU_MEAN_KEY.into(), self.wiou_iou_mean.to_string());
            if self.model.has_o2o() {
                meta.extra.insert(WIOU_IOU_MEAN_O2O_KEY.into(), self.wiou_iou_mean_o2o.to_string());
            }
        }
        let rng = RngState {
            seed: self.cfg.seed,
            streams: BTreeMap::from([("init".to_string(), Rng::seed(self.cfg.seed))]),
        };
        let mut train = serde_json::to_value(&self.cfg).expect("config serialises");
        train[TRAIN_IMAGES_KEY] = serde_json::json!(self.data.train.len());
        if let Some(s) = &self.sources {
            train[SOURCES_KEY] = serde_json::json!(s);
        }
        if self.rfs_positives_only {
            train[super::RFS_POSITIVE_EPOCH_LEN] = serde_json::json!(self.loader.epoch_len());
        }
        if let Some(swarm) = &self.swarm {
            train["swarm_size"] = serde_json::json!(swarm.size());
        }
        train[CLOSE_MOSAIC_KEY] = serde_json::json!(self.cfg.augment.close_mosaic_epochs(self.cfg.epochs));
        let parts = CheckpointParts {
            model: &self.model,
            ema: self.ema.as_ref().map(|e| e as &dyn EmaState),
            optimizer: self.opt.as_ref(),
            schedule: &self.sched,
            rng: &rng,
            epoch: self.epoch as u64,
            best: self.best,
            train_config: &train,
        };
        let (map, mut tensors) = folo_nn::io::checkpoint_contents_any_with_lora(
            &FileMetadata::Detect(meta),
            &parts,
            self.distill_adapters.as_ref().map(|a| a as &dyn Module),
            self.aux_head.as_ref().map(|a| a as &dyn Module),
            self.lora.as_ref().map(|l| l as &dyn Module),
        )?;
        for (_, t) in tensors.iter_mut().filter(|(_, t)| t.device().is_cpu()) {
            *t = folo_core::Tensor::from_storage(
                folo_core::Storage::Cpu(t.to_cpu_storage()?),
                t.shape().clone(),
            )?;
        }
        download_all(&mut tensors)?;
        Ok((map, tensors))
    }

    /// Build metadata for an unfused `weights/epoch_NNN.folo` snapshot (`folo.kind = "weights"`,
    /// `folo.fused = "false"`, 1-based `folo.epoch`, and epoch validation metrics).
    pub(super) fn epoch_weights_metadata(
        &self,
        epoch: u32,
        metrics: &folo_api::ValMetrics,
    ) -> Result<BTreeMap<String, String>> {
        let mut meta = self.model.metadata()?;
        meta.kind = FileKind::Weights;
        meta.fused = false;
        if metrics.map50.is_finite()
            && metrics.map50_95.is_finite()
            && metrics.precision.is_finite()
            && metrics.recall.is_finite()
        {
            meta.metrics = Some(Metrics {
                map50: metrics.map50 as f64,
                map50_95: metrics.map50_95 as f64,
                precision: metrics.precision as f64,
                recall: metrics.recall as f64,
                best_f1_conf: metrics.best_f1_conf.filter(|c| c.is_finite()).map(f32_decimal),
            });
        }
        meta.created = Some(rfc3339_now());
        if self.extra_meta.get(crate::preset::COCO_FIT_META_KEY).is_some_and(|v| v.trim() == "true") {
            meta.extra.insert(crate::preset::COCO_FIT_META_KEY.into(), "true".into());
        }
        meta.extra.insert("folo.epoch".into(), (epoch + 1).to_string());
        let mut map = meta.to_map();
        map.insert("folo.fused".into(), "false".into());
        Ok(map)
    }

    /// Atomically write a clean mid-epoch weights snapshot (`folo.kind = "weights"`) to `path`,
    /// containing live model weights, optional `ema.*` weights, and `folo.epoch` / `folo.step` metadata.
    pub(super) fn save_step_weights(&self, path: &Path, epoch: u32, step: u64) -> Result<()> {
        let _g = folo_core::no_grad();
        if let Some(lora) = &self.lora {
            lora.sync_ema(self.ema.as_ref())?;
        }
        let mut meta = self.model.metadata()?;
        meta.kind = FileKind::Weights;
        meta.created = Some(rfc3339_now());
        meta.extra.insert("folo.epoch".into(), (epoch + 1).to_string());
        meta.extra.insert(STEP_KEY.into(), step.to_string());
        let map = meta.to_map();
        let mut tensors: Vec<(String, folo_core::Tensor)> =
            self.model.named_tensors().into_iter().map(|t| (t.name, t.tensor)).collect();
        if let Some(ema) = &self.ema {
            tensors.extend(ema.ema_tensors().into_iter().map(|(n, t)| (format!("ema.{n}"), t)));
        }
        download_all(&mut tensors)?;
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|e| Error::io(parent, e))?;
        }
        Ok(folo_nn::io::safetensors::write_file(path, Some(&map), &tensors)?)
    }

    /// Snapshot `weights/step.folo` (when `opts_dir` is configured on the leader) and emit a structured
    /// mid-epoch progress log. Leaves `weights/last.folo`, RNG, EMA, and optimizer state untouched.
    pub(super) fn record_step_checkpoint(&mut self, ctx: StepLogContext) -> Result<()> {
        let is_follower = self.swarm.as_ref().is_some_and(|s| s.rank() != 0);
        let saved = if !is_follower && let Some(dir) = &self.opts_dir {
            let path = dir.join("weights/step.folo");
            self.save_step_weights(&path, ctx.epoch, ctx.opt_step)?;
            true
        } else {
            false
        };
        let [b, c, d] = ctx.mean_loss;
        let saved_note = if saved { "; saved weights/step.folo" } else { "" };
        self.emitter.log(
            LogLevel::Info,
            format!(
                "epoch {} batch {}/{} step {}: loss box {b:.4} cls {c:.4} dfl {d:.4}, lr {:.6}, {:.1} img/s{saved_note}",
                ctx.epoch + 1,
                ctx.batch + 1,
                ctx.nb,
                ctx.opt_step,
                ctx.lr,
                ctx.imgs_per_s,
            ),
        );
        Ok(())
    }
}

/// Metrics passed to [`Trainer::record_step_checkpoint`].
pub(super) struct StepLogContext {
    pub(super) epoch: u32,
    pub(super) batch: usize,
    pub(super) nb: usize,
    pub(super) opt_step: u64,
    pub(super) lr: f64,
    pub(super) mean_loss: [f64; 3],
    pub(super) imgs_per_s: f64,
}

/// Filter an already-downloaded checkpoint tensor list down to unfused weights tensors
/// (`Namespace::Model` plus optional complete `ema.*`, excluding `ema.__*` counters and all
/// training-only namespaces) without cloning tensor storage or triggering device transfers.
pub(super) fn filter_weights_snapshot_tensors(
    tensors: Vec<(String, folo_core::Tensor)>,
) -> Vec<(String, folo_core::Tensor)> {
    tensors
        .into_iter()
        .filter(|(name, _)| match Namespace::of(name) {
            Namespace::Model => true,
            Namespace::Ema => !name.starts_with("ema.__"),
            Namespace::Optim
            | Namespace::Sched
            | Namespace::DistillAdapter
            | Namespace::AuxHead
            | Namespace::Lora
            | Namespace::Reserved => false,
        })
        .collect()
}

pub(crate) const DOWNLOAD_CHUNK: u64 = 128 << 20;

/// Replace device tensors by host copies in batched chunks of at most [`DOWNLOAD_CHUNK`] bytes per dtype. A larger
/// tensor is a chunk of its own.
pub(crate) fn download_all(tensors: &mut [(String, folo_core::Tensor)]) -> folo_core::Result<()> {
    download_all_chunked(tensors, DOWNLOAD_CHUNK)
}

pub(super) fn download_all_chunked(
    tensors: &mut [(String, folo_core::Tensor)],
    chunk: u64,
) -> folo_core::Result<()> {
    let _g = folo_core::no_grad();
    let mut groups: Vec<((Device, folo_core::DType), Vec<usize>)> = Vec::new();
    for (i, (_, t)) in tensors.iter_mut().enumerate().filter(|(_, (_, t))| !t.device().is_cpu()) {
        if t.numel() == 0 {
            *t = t.to_device(Device::Cpu)?;
            continue;
        }
        let key = (t.device(), t.dtype());
        match groups.iter_mut().find(|(k, _)| *k == key) {
            Some((_, v)) => v.push(i),
            None => groups.push((key, vec![i])),
        }
    }
    for ((dev, dtype), idx) in groups {
        let limit = folo_gpu::context_for(dev)
            .map_or(u64::MAX, |c| c.caps().max_buffer_size.min(c.caps().max_storage_buffer_binding_size));
        let (max, elem, mut rest) = (chunk.min(limit).max(1), dtype.size_in_bytes() as u64, &idx[..]);
        while !rest.is_empty() {
            let mut bytes = 0;
            let take = rest
                .iter()
                .take_while(|&&i| {
                    bytes += tensors[i].1.numel() as u64 * elem;
                    bytes <= max
                })
                .count()
                .max(1);
            let (part, tail) = rest.split_at(take);
            rest = tail;
            let flat = part
                .iter()
                .map(|&i| tensors[i].1.reshape([tensors[i].1.numel()]))
                .collect::<folo_core::Result<Vec<_>>>()?;
            let host = folo_core::Tensor::cat(&flat, 0)?.to_device(Device::Cpu)?;
            drop(flat);
            let mut start = 0;
            for &i in part {
                let n = tensors[i].1.numel();
                tensors[i].1 = host.narrow(0, start, n)?.reshape(tensors[i].1.shape().clone())?;
                start += n;
            }
        }
    }
    Ok(())
}
