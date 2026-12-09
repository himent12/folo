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
use serde::{Deserialize, Serialize};

use super::config::OmniTrainConfig;
use super::trainer::validate_dataset_classes;
use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result};

/// Serializable checkpoint state for interleaved auxiliary vision co-training
/// (`folo.omni.aux_vision_state`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(crate) struct AuxVisionResumeState {
    /// True when the checkpoint was saved with an attached auxiliary vision dataset.
    pub used_aux_vision: bool,
    /// Auxiliary epoch index of the last committed batch (or next epoch to open when
    /// `batches_drawn_in_epoch == 0`).
    pub epoch_cursor: u32,
    /// Number of non-empty batches already committed from `epoch_cursor`.
    pub batches_drawn_in_epoch: usize,
    /// Committed world optimizer steps elapsed since the last committed auxiliary vision step.
    pub world_steps_since_aux: usize,
    /// Optional YOLO augmentation config attached to the auxiliary vision loader (`None` when disabled).
    #[serde(default)]
    pub augment: Option<AugmentConfig>,
}

/// Peeked auxiliary vision batch held across forward/backward until `apply_optimizer_step` commits.
pub(super) struct PendingAuxBatch {
    pub(super) batch: Batch,
    epoch_cursor: u32,
    batches_drawn_in_epoch: usize,
}

/// Deterministic cycling static-image vision batch provider interleaved into world training steps.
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
    /// Validate `ds` against `mcfg` (and Joint world sidecar classes when present) and build a
    /// deterministic cycling [`DataLoader`] with optional YOLO `augment` config.
    pub(super) fn new(
        ds: Arc<dyn Dataset>,
        augment: Option<AugmentConfig>,
        mcfg: &OmniModelConfig,
        tcfg: &OmniTrainConfig,
        world_box_classes: Option<&[String]>,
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
        if tcfg.mode == OmniTrainMode::Joint
            && let Some(world_classes) = world_box_classes
            && ds.class_names() != world_classes
        {
            return Err(OmniError::Invalid(format!(
                "auxiliary vision dataset class order {:?} does not match Joint training world dataset classes {world_classes:?}",
                ds.class_names()
            )));
        }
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
                // Keep `epochs: 0` (unknown/open-ended) so cycling auxiliary epochs never
                // prematurely trigger `close_mosaic` based on the world epoch count.
                epochs: 0,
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

    /// Return `true` when the current world optimizer window should co-accumulate an auxiliary
    /// vision batch (read-only; cadence is committed only after `apply_optimizer_step` succeeds).
    pub(super) fn is_due(&self, aux_vision_every: usize) -> bool {
        aux_vision_every > 0 && self.world_steps_since_aux.saturating_add(1) >= aux_vision_every
    }

    /// Borrow/take the pending non-empty static-image [`PendingAuxBatch`] without advancing the
    /// committed cursor. Call [`Self::put_back_pending`] immediately after forward/backward so an
    /// aborted/skipped optimizer step retains the exact same batch for the next valid step.
    pub(super) fn take_pending_batch(&mut self) -> Result<PendingAuxBatch> {
        if let Some(pending) = self.pending.take() {
            return Ok(pending);
        }
        for _ in 0..3 {
            if self.iter.is_none() {
                self.iter = Some(self.loader.epoch(self.iter_epoch));
                self.iter_batches_drawn = 0;
            }
            let iter = self.iter.as_mut().expect("initialized");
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
        Err(OmniError::Invalid("OmniTrainer auxiliary vision loader yielded zero non-empty batches".into()))
    }

    /// Retain `pending` until [`Self::commit_step`] is invoked after a finite optimizer update.
    pub(super) fn put_back_pending(&mut self, pending: PendingAuxBatch) {
        self.pending = Some(pending);
    }

    /// Commit one applied optimizer step (`applied == true`), advancing the auxiliary batch cursor
    /// (if `ran_aux`) or the world-step cadence counter (otherwise).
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

    /// Snapshot committed co-training cursor and cadence state for checkpoint persistence.
    pub(super) fn resume_state(&self) -> AuxVisionResumeState {
        AuxVisionResumeState {
            used_aux_vision: true,
            epoch_cursor: self.committed_epoch_cursor,
            batches_drawn_in_epoch: self.committed_batches_drawn,
            world_steps_since_aux: self.world_steps_since_aux,
            augment: self.augment,
        }
    }

    /// Restore committed cursor and cadence state from a checkpoint, validating that the attached
    /// augmentation config matches and fast-forwarding the deterministic [`DataLoader`] iterator to
    /// the exact saved batch offset.
    pub(super) fn restore(&mut self, state: AuxVisionResumeState) -> Result<()> {
        if self.augment != state.augment {
            return Err(OmniError::Invalid(format!(
                "cannot resume auxiliary vision dataset: augment config {:?} does not match checkpoint augment config {:?}",
                self.augment, state.augment
            )));
        }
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
                let batch = batch_res?;
                if !batch.is_empty() {
                    skipped += 1;
                    if skipped == state.batches_drawn_in_epoch {
                        break;
                    }
                }
            }
            if skipped < state.batches_drawn_in_epoch {
                return Err(OmniError::Invalid(format!(
                    "cannot resume auxiliary vision dataset: checkpoint expects {} batches drawn in aux epoch {}, but dataset yielded only {skipped}",
                    state.batches_drawn_in_epoch, state.epoch_cursor
                )));
            }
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
    use folo_world::WorldActionConfig;

    use super::{AuxVisionResumeState, AuxVisionState};
    use crate::config::{OmniModelConfig, OmniScale};
    use crate::train::config::OmniTrainConfig;

    fn make_aux_state(
        dir: &TestDir,
        images: usize,
        batch_size: usize,
        aux_every: usize,
    ) -> (Arc<dyn folo_data::Dataset>, OmniModelConfig, OmniTrainConfig, AuxVisionState) {
        let synth_cfg = SyntheticConfig { images, imgsz: 32, seed: 5101, ..Default::default() };
        write_yolo(&synth_cfg, dir.path(), ImageFormat::Png).unwrap();
        let loaded = open(dir.path()).unwrap();
        let ds: Arc<dyn folo_data::Dataset> = Arc::new(loaded.split(Split::Train).clone());
        let mcfg = OmniModelConfig::new(
            OmniScale::TinyTest,
            [32, 32],
            loaded.classes.len(),
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_class_names(loaded.classes.clone());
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

    #[test]
    fn skipped_steps_retain_pending_batch_and_cadence_and_restore_matches_exact_cursor() {
        let dir = TestDir::new("omni-aux-pending-commit");
        // 4 images / batch_size 2 => 2 batches per aux epoch.
        let (ds, mcfg, tcfg, mut aux) = make_aux_state(&dir, 4, 2, 2);
        assert_eq!(
            aux.loader.config().epochs,
            0,
            "AuxVisionState LoaderConfig must use epochs = 0 so cycling aux epochs never close mosaic"
        );

        // World step 1 skipped (not due, not committed): cadence must stay at 0.
        assert!(!aux.is_due(2));
        assert_eq!(aux.resume_state().world_steps_since_aux, 0);

        // World step 1 committed (not due): cadence becomes 1.
        aux.commit_step(2, false);
        assert_eq!(aux.resume_state().world_steps_since_aux, 1);

        // World step 2 IS due: peek batch 0, simulate AMP overflow (do NOT commit!).
        assert!(aux.is_due(2));
        let p0_first = aux.take_pending_batch().unwrap();
        let b0_imgs = p0_first.batch.images.clone();
        aux.put_back_pending(p0_first);
        // Uncommitted step must NOT advance resume_state or reset cadence.
        assert_eq!(
            aux.resume_state(),
            AuxVisionResumeState {
                used_aux_vision: true,
                epoch_cursor: 0,
                batches_drawn_in_epoch: 0,
                world_steps_since_aux: 1,
                augment: None,
            }
        );
        assert!(aux.is_due(2), "skipped step must keep aux due on next valid update");

        // Next valid step reuses the EXACT same pending batch 0, then commits.
        let p0_retry = aux.take_pending_batch().unwrap();
        assert_eq!(p0_retry.batch.images, b0_imgs, "retried step must receive identical pending batch");
        aux.put_back_pending(p0_retry);
        aux.commit_step(2, true);
        assert_eq!(
            aux.resume_state(),
            AuxVisionResumeState {
                used_aux_vision: true,
                epoch_cursor: 0,
                batches_drawn_in_epoch: 1,
                world_steps_since_aux: 0,
                augment: None,
            }
        );

        // Advance one non-aux step, then consume & commit batch 1 (end of aux epoch 0).
        aux.commit_step(2, false);
        let p1 = aux.take_pending_batch().unwrap();
        let b1_imgs = p1.batch.images.clone();
        assert_ne!(b1_imgs, b0_imgs);
        aux.put_back_pending(p1);
        aux.commit_step(2, true);
        assert_eq!(
            aux.resume_state(),
            AuxVisionResumeState {
                used_aux_vision: true,
                epoch_cursor: 0,
                batches_drawn_in_epoch: 2,
                world_steps_since_aux: 0,
                augment: None,
            }
        );

        // Now peek first batch of aux epoch 1, skip it (overflow!), and verify resume_state STILL
        // points to (epoch=0, drawn=2) and restoring into a fresh AuxVisionState yields the exact
        // same aux epoch-1 batch!
        aux.commit_step(2, false);
        let p2_skip = aux.take_pending_batch().unwrap();
        let b2_imgs = p2_skip.batch.images.clone();
        aux.put_back_pending(p2_skip);
        let saved = aux.resume_state();
        assert_eq!(
            saved,
            AuxVisionResumeState {
                used_aux_vision: true,
                epoch_cursor: 0,
                batches_drawn_in_epoch: 2,
                world_steps_since_aux: 1,
                augment: None,
            }
        );

        let mut restored = AuxVisionState::new(ds, None, &mcfg, &tcfg, None).unwrap();
        restored.restore(saved).unwrap();
        assert!(restored.is_due(2));
        let p2_restored = restored.take_pending_batch().unwrap();
        assert_eq!(
            p2_restored.batch.images, b2_imgs,
            "restored aux state must yield bit-identical batch across epoch wrap-around"
        );
    }
}
