//! Interleaved multi-dataset Vision + World co-training ([`AuxVisionState`]) for
//! [`super::OmniTrainer`].
//!
//! Pairs a standard static-image [`folo_data::Dataset`] (YOLO / COCO / VOC / synthetic) with full
//! YOLO augmentation (`mosaic`, `affine`, `HSV`, `flip`, `mixup`, `copy-paste`) alongside a `Joint`
//! or `WorldSelfSupervised` world dataset so shared `encoder + neck + detect_head` representations
//! generalize cleanly to rare classes (e.g. urban dashcam pedestrians) without interrupting the
//! world training schedule.

use std::sync::Arc;

use folo_api::OmniTrainMode;
use folo_data::{AugmentConfig, Batch, CacheMode, DataLoader, Dataset, EpochIter, LoaderConfig};

use super::config::OmniTrainConfig;
use super::trainer::validate_dataset_classes;
use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result};

/// Deterministic cycling static-image vision batch provider interleaved into world training steps.
pub(super) struct AuxVisionState {
    loader: DataLoader,
    epoch_cursor: u32,
    iter: Option<EpochIter>,
    world_steps_since_aux: usize,
}

impl AuxVisionState {
    /// Validate `ds` against `mcfg` and build a deterministic cycling [`DataLoader`] with optional
    /// YOLO `augment` config.
    pub(super) fn new(
        ds: Arc<dyn Dataset>,
        augment: Option<AugmentConfig>,
        mcfg: &OmniModelConfig,
        tcfg: &OmniTrainConfig,
    ) -> Result<Self> {
        if tcfg.mode == OmniTrainMode::VisionOnly {
            return Err(OmniError::Invalid(
                "OmniTrainer::with_aux_vision_dataset is only supported in Joint or WorldSelfSupervised mode (use OmniTrainer::new_vision for VisionOnly)"
                    .into(),
            ));
        }
        if mcfg.image_size[0] != mcfg.image_size[1] {
            return Err(OmniError::Invalid(format!(
                "OmniTrainer::with_aux_vision_dataset requires square model image_size for DataLoader, got {:?}",
                mcfg.image_size
            )));
        }
        let imgsz = mcfg.image_size[0] as u32;
        validate_dataset_classes("auxiliary vision dataset", ds.class_names(), mcfg)?;
        let cache = if tcfg.cache_ram { CacheMode::Ram } else { CacheMode::None };
        let loader = DataLoader::new(
            ds,
            LoaderConfig {
                batch_size: tcfg.batch_size,
                imgsz,
                workers: tcfg.loader_workers,
                shuffle: true,
                drop_last: false,
                seed: tcfg.seed ^ 0xC07A_1901,
                augment,
                epochs: tcfg.epochs,
                u8_images: false,
                cache,
                ..LoaderConfig::default()
            },
        )?;
        if loader.batches_per_epoch() == 0 {
            return Err(OmniError::Invalid(
                "OmniTrainer::with_aux_vision_dataset: auxiliary dataset produced zero batches".into(),
            ));
        }
        Ok(Self { loader, epoch_cursor: 0, iter: None, world_steps_since_aux: 0 })
    }

    /// Record one completed world optimizer window and return `true` when an auxiliary vision batch
    /// should be co-accumulated into the same optimizer step.
    pub(super) fn should_run_step(&mut self, aux_vision_every: usize) -> bool {
        if aux_vision_every == 0 {
            return false;
        }
        self.world_steps_since_aux += 1;
        if self.world_steps_since_aux >= aux_vision_every {
            self.world_steps_since_aux = 0;
            true
        } else {
            false
        }
    }

    /// Pull the next non-empty static-image [`Batch`], deterministically cycling to the next
    /// shuffled epoch whenever the auxiliary loader reaches its end.
    pub(super) fn next_batch(&mut self) -> Result<Batch> {
        for _ in 0..3 {
            if self.iter.is_none() {
                let ep = self.epoch_cursor;
                self.epoch_cursor = self.epoch_cursor.wrapping_add(1);
                self.iter = Some(self.loader.epoch(ep));
            }
            let iter = self.iter.as_mut().expect("initialized");
            for batch_res in iter.by_ref() {
                let batch = batch_res?;
                if !batch.is_empty() {
                    return Ok(batch);
                }
            }
            self.iter = None;
        }
        Err(OmniError::Invalid("OmniTrainer auxiliary vision loader yielded zero non-empty batches".into()))
    }
}
