//! Checkpoints: [`Trainer::save_checkpoint`], host snapshots, and batched device-to-host downloads.

use std::collections::BTreeMap;
use std::path::Path;

use folo_core::Device;
use folo_core::rng::Rng;
use folo_nn::EmaState;
use folo_nn::io::{CheckpointParts, FileContents, Metrics, RngState};

use super::{
    AMP_KEY, CLOSE_MOSAIC_KEY, NONFINITE_STREAK_KEY, TRAIN_IMAGES_KEY, Trainer, WIOU_IOU_MEAN_KEY,
    WIOU_IOU_MEAN_O2O_KEY, f32_decimal, rfc3339_now,
};
use crate::error::{Error, Result};
use crate::loss::BoxLossKind;

impl Trainer {
    /// Write the complete training state (FORMAT.md checkpoint) to `path`, atomically, at an epoch boundary.
    pub fn save_checkpoint(&self, path: impl AsRef<Path>) -> Result<()> {
        let (map, tensors) = self.checkpoint_snapshot()?;
        Ok(folo_nn::io::safetensors::write_file(path.as_ref(), Some(&map), &tensors)?)
    }

    pub(super) fn checkpoint_snapshot(&self) -> Result<FileContents> {
        if !self.at_boundary {
            return Err(Error::Config(format!(
                "a checkpoint can only be written at an epoch boundary; this run stopped inside epoch {}",
                self.epoch + 1
            )));
        }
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
        let (map, mut tensors) = folo_nn::io::checkpoint_contents_with_adapters(
            &meta,
            &parts,
            self.distill_adapters.as_ref().map(|a| a as &dyn folo_nn::Module),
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
}

pub(super) const DOWNLOAD_CHUNK: u64 = 128 << 20;

/// Replace device tensors by host copies in batched chunks of at most [`DOWNLOAD_CHUNK`] bytes per dtype.
pub(crate) fn download_all(tensors: &mut [(String, folo_core::Tensor)]) -> Result<()> {
    download_all_chunked(tensors, DOWNLOAD_CHUNK)
}

pub(super) fn download_all_chunked(tensors: &mut [(String, folo_core::Tensor)], chunk: u64) -> Result<()> {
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
