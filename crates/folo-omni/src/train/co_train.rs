//! Interleaved multi-dataset Vision + World co-training ([`AuxVisionState`]) for [`super::OmniTrainer`].

use std::sync::Arc;

use folo_api::OmniTrainMode;
use folo_data::{AugmentConfig, Batch, CacheMode, DataLoader, Dataset, EpochIter, LoaderConfig};
use serde::{Deserialize, Serialize};

use super::config::OmniTrainConfig;
use super::trainer::validate_dataset_classes;
use crate::config::OmniModelConfig;
use crate::error::{Result, bail_omni, ensure_omni};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(crate) struct AuxVisionResumeState {
    pub used_aux_vision: bool,
    pub epoch_cursor: u32,
    pub batches_drawn_in_epoch: usize,
    pub world_steps_since_aux: usize,
    #[serde(default)]
    pub augment: Option<AugmentConfig>,
}

pub(super) struct PendingAuxBatch {
    pub(super) batch: Batch,
    epoch_cursor: u32,
    batches_drawn_in_epoch: usize,
}

pub(super) struct AuxVisionState {
    loader: DataLoader,
    augment: Option<AugmentConfig>,
    committed_epoch_cursor: u32,
    committed_batches_drawn: usize,
    iter_epoch: u32,
    iter_batches_drawn: usize,
    iter: Option<EpochIter>,
    pending: Option<PendingAuxBatch>,
    world_steps_since_aux: usize,
}

impl AuxVisionState {
    pub(super) fn new(
        ds: Arc<dyn Dataset>,
        augment: Option<AugmentConfig>,
        mcfg: &OmniModelConfig,
        tcfg: &OmniTrainConfig,
        world_box_classes: Option<&[String]>,
    ) -> Result<Self> {
        ensure_omni!(
            tcfg.mode != OmniTrainMode::VisionOnly,
            "OmniTrainer::with_aux_vision_dataset is only supported in Joint or WorldSelfSupervised mode (use OmniTrainer::new_vision for VisionOnly)"
        );
        ensure_omni!(
            !matches!(
                tcfg.adapt_scope,
                super::config::OmniAdaptScope::DynamicsAndBridgesOnly
                    | super::config::OmniAdaptScope::DynamicsNormAndBridges
            ),
            "OmniTrainer::with_aux_vision_dataset cannot be combined with adapt_scope {:?} because encoder/neck/detect_head are frozen",
            tcfg.adapt_scope
        );
        let size = [mcfg.image_size[0] as u32, mcfg.image_size[1] as u32];
        validate_dataset_classes("auxiliary vision dataset", ds.class_names(), mcfg)?;
        if tcfg.mode == OmniTrainMode::Joint
            && let Some(world_classes) = world_box_classes
        {
            ensure_omni!(
                ds.class_names() == world_classes,
                "auxiliary vision dataset class order {:?} does not match Joint training world dataset classes {world_classes:?}",
                ds.class_names()
            );
        }
        let loader = DataLoader::new_rect(
            ds,
            LoaderConfig {
                batch_size: tcfg.batch_size,
                imgsz: size[0].max(size[1]),
                workers: tcfg.loader_workers,
                shuffle: true,
                drop_last: false,
                seed: tcfg.seed ^ 0xC07A_1901,
                augment,
                epochs: 0,
                u8_images: false,
                cache: if tcfg.cache_ram { CacheMode::Ram } else { CacheMode::None },
                ..LoaderConfig::default()
            },
            size,
        )?;
        ensure_omni!(
            loader.batches_per_epoch() > 0,
            "OmniTrainer::with_aux_vision_dataset: auxiliary dataset produced zero batches"
        );
        Ok(Self {
            loader,
            augment,
            committed_epoch_cursor: 0,
            committed_batches_drawn: 0,
            iter_epoch: 0,
            iter_batches_drawn: 0,
            iter: None,
            pending: None,
            world_steps_since_aux: 0,
        })
    }

    pub(super) fn is_due(&self, aux_vision_every: usize) -> bool {
        aux_vision_every > 0 && self.world_steps_since_aux.saturating_add(1) >= aux_vision_every
    }

    pub(super) fn take_pending_batch(&mut self) -> Result<PendingAuxBatch> {
        if let Some(pending) = self.pending.take() {
            return Ok(pending);
        }
        for _ in 0..3 {
            let iter = self.iter.get_or_insert_with(|| {
                self.iter_batches_drawn = 0;
                self.loader.epoch(self.iter_epoch)
            });
            for batch_res in iter.by_ref() {
                let batch = batch_res?;
                if !batch.is_empty() {
                    self.iter_batches_drawn += 1;
                    return Ok(PendingAuxBatch {
                        batch,
                        epoch_cursor: self.iter_epoch,
                        batches_drawn_in_epoch: self.iter_batches_drawn,
                    });
                }
            }
            self.iter = None;
            self.iter_epoch = self.iter_epoch.wrapping_add(1);
            self.iter_batches_drawn = 0;
        }
        bail_omni!("OmniTrainer auxiliary vision loader yielded zero non-empty batches");
    }

    pub(super) fn put_back_pending(&mut self, pending: PendingAuxBatch) {
        self.pending = Some(pending);
    }

    pub(super) fn commit_step(&mut self, aux_vision_every: usize, ran_aux: bool) {
        if ran_aux {
            if let Some(p) = self.pending.take() {
                self.committed_epoch_cursor = p.epoch_cursor;
                self.committed_batches_drawn = p.batches_drawn_in_epoch;
            }
            self.world_steps_since_aux = 0;
        } else if aux_vision_every > 0 {
            self.world_steps_since_aux = self.world_steps_since_aux.saturating_add(1);
        }
    }

    pub(super) fn resume_state(&self) -> AuxVisionResumeState {
        AuxVisionResumeState {
            used_aux_vision: true,
            epoch_cursor: self.committed_epoch_cursor,
            batches_drawn_in_epoch: self.committed_batches_drawn,
            world_steps_since_aux: self.world_steps_since_aux,
            augment: self.augment,
        }
    }

    pub(super) fn restore(&mut self, state: AuxVisionResumeState) -> Result<()> {
        ensure_omni!(
            self.augment == state.augment,
            "cannot resume auxiliary vision dataset: augment config {:?} does not match checkpoint augment config {:?}",
            self.augment,
            state.augment
        );
        self.committed_epoch_cursor = state.epoch_cursor;
        self.committed_batches_drawn = state.batches_drawn_in_epoch;
        self.iter_epoch = state.epoch_cursor;
        self.iter_batches_drawn = 0;
        self.iter = None;
        self.pending = None;
        self.world_steps_since_aux = state.world_steps_since_aux;

        if state.batches_drawn_in_epoch > 0 {
            let mut iter = self.loader.epoch(state.epoch_cursor);
            let mut skipped = 0usize;
            for batch_res in iter.by_ref() {
                if !batch_res?.is_empty() {
                    skipped += 1;
                    if skipped == state.batches_drawn_in_epoch {
                        break;
                    }
                }
            }
            ensure_omni!(
                skipped >= state.batches_drawn_in_epoch,
                "cannot resume auxiliary vision dataset: checkpoint expects {} batches drawn in aux epoch {}, but dataset yielded only {skipped}",
                state.batches_drawn_in_epoch,
                state.epoch_cursor
            );
            self.iter_batches_drawn = skipped;
            self.iter = Some(iter);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use folo_api::OmniTrainMode;
    use folo_data::synthetic::{SyntheticConfig, write_yolo};
    use folo_data::{ImageFormat, Split, open};
    use folo_test_support::TestDir;

    use super::{AuxVisionResumeState, AuxVisionState};
    use crate::config::OmniModelConfig;
    use crate::test_util::tiny_disc_cfg;
    use crate::train::config::OmniTrainConfig;

    fn make_aux_state(
        dir: &TestDir,
        images: usize,
        batch_size: usize,
        aux_every: usize,
    ) -> (Arc<dyn folo_data::Dataset>, OmniModelConfig, OmniTrainConfig, AuxVisionState) {
        write_yolo(
            &SyntheticConfig { images, imgsz: 32, seed: 5101, ..Default::default() },
            dir.path(),
            ImageFormat::Png,
        )
        .unwrap();
        let loaded = open(dir.path()).unwrap();
        let ds: Arc<dyn folo_data::Dataset> = Arc::new(loaded.split(Split::Train).clone());
        let mcfg = tiny_disc_cfg(loaded.classes.len()).with_class_names(loaded.classes.clone());
        let tcfg = OmniTrainConfig {
            mode: OmniTrainMode::WorldSelfSupervised,
            epochs: 2,
            batch_size,
            aux_vision_every: aux_every,
            seed: 5102,
            ..OmniTrainConfig::default()
        };
        let state = AuxVisionState::new(ds.clone(), None, &mcfg, &tcfg, None).unwrap();
        (ds, mcfg, tcfg, state)
    }

    fn want_state(
        epoch_cursor: u32,
        batches_drawn_in_epoch: usize,
        world_steps_since_aux: usize,
    ) -> AuxVisionResumeState {
        AuxVisionResumeState {
            used_aux_vision: true,
            epoch_cursor,
            batches_drawn_in_epoch,
            world_steps_since_aux,
            augment: None,
        }
    }

    #[test]
    fn skipped_steps_retain_pending_batch_and_cadence_and_restore_matches_exact_cursor() {
        let dir = TestDir::new("omni-aux-pending-commit");
        let (ds, mcfg, tcfg, mut aux) = make_aux_state(&dir, 4, 2, 2);
        assert_eq!(aux.loader.config().epochs, 0);
        assert!(!aux.is_due(2));
        assert_eq!(aux.resume_state().world_steps_since_aux, 0);

        aux.commit_step(2, false);
        assert_eq!(aux.resume_state().world_steps_since_aux, 1);
        assert!(aux.is_due(2));

        let p0_first = aux.take_pending_batch().unwrap();
        let b0_imgs = p0_first.batch.images.clone();
        aux.put_back_pending(p0_first);
        assert_eq!(aux.resume_state(), want_state(0, 0, 1));
        assert!(aux.is_due(2));

        let p0_retry = aux.take_pending_batch().unwrap();
        assert_eq!(p0_retry.batch.images, b0_imgs);
        aux.put_back_pending(p0_retry);
        aux.commit_step(2, true);
        assert_eq!(aux.resume_state(), want_state(0, 1, 0));

        aux.commit_step(2, false);
        let p1 = aux.take_pending_batch().unwrap();
        assert_ne!(p1.batch.images, b0_imgs);
        aux.put_back_pending(p1);
        aux.commit_step(2, true);
        assert_eq!(aux.resume_state(), want_state(0, 2, 0));

        aux.commit_step(2, false);
        let p2_skip = aux.take_pending_batch().unwrap();
        let b2_imgs = p2_skip.batch.images.clone();
        aux.put_back_pending(p2_skip);
        let saved = aux.resume_state();
        assert_eq!(saved, want_state(0, 2, 1));

        let mut restored = AuxVisionState::new(ds, None, &mcfg, &tcfg, None).unwrap();
        restored.restore(saved).unwrap();
        assert!(restored.is_due(2));
        assert_eq!(restored.take_pending_batch().unwrap().batch.images, b2_imgs);
    }
}
