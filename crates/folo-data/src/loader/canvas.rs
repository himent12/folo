//! Validation canvases selected either before the epoch or from the decoded RGB image.

use super::{
    BatchAlloc, CacheMode, DataError, DataLoader, Dataset, DoneSample, LoaderConfig, Result, Shared, Slot,
};
use crate::Image;
use std::sync::Arc;

type Select = dyn Fn(&Image) -> [u32; 2] + Send + Sync;

pub(super) enum Canvases {
    ByIndex(Box<[[u32; 2]]>),
    ByImage(Box<Select>),
}

pub(super) fn check_config(cfg: &LoaderConfig) -> Result<()> {
    if cfg.shuffle
        || cfg.augment.is_some()
        || cfg.cache != CacheMode::None
        || cfg.multi_scale != 0.0
        || cfg.repeat_factor_t != 0.0
        || cfg.vfm.is_some()
        || cfg.vfm_p4
    {
        return Err(DataError::Config(
            "validation canvases require unshuffled data without augmentation, RAM cache, multi-scale, repeat-factor sampling or VFM"
                .into(),
        ));
    }
    Ok(())
}

pub(super) fn fits([w, h]: [u32; 2], side: u32) -> bool {
    w.min(h) >= 8 && w.max(h) <= u32::MAX / 2 && u64::from(w) * u64::from(h) <= u64::from(side).pow(2)
}

impl DataLoader {
    /// Choose a validation canvas from the decoded RGB pixels before resizing.
    /// Use unshuffled, uncached validation with batch size one. The callback runs
    /// on loader workers and should give the same result for identical pixels.
    /// It must return `[width, height]` with sides of at least 8 and area at most
    /// `cfg.imgsz²`. Replacement images are sized from their own pixels.
    pub fn new_val_by_image(
        ds: Arc<dyn Dataset>,
        cfg: LoaderConfig,
        select: impl Fn(&Image) -> [u32; 2] + Send + Sync + 'static,
    ) -> Result<Self> {
        check_config(&cfg)?;
        if cfg.batch_size != 1 {
            return Err(DataError::Config("sizing by image requires batch size 1".into()));
        }
        let side = cfg.imgsz;
        Self::new_inner(ds, cfg, [side; 2], Some(Canvases::ByImage(Box::new(select))))
    }
}

impl Shared {
    pub(super) fn produce_by_image(&self, index: usize) -> Result<DoneSample> {
        let Some(Canvases::ByImage(select)) = &self.canvases else { unreachable!() };
        let run = || {
            let sample = self.fetch(index)?;
            let size = select(sample.image());
            // The loader checked the largest permitted allocation at construction.
            if !fits(size, self.cfg.imgsz) {
                return Err(DataError::Config(format!(
                    "invalid validation canvas {size:?} at index {index}"
                )));
            }
            let alloc = BatchAlloc::new(1, size, self.cfg.u8_images, self.batch_pool.clone());
            let mut slot = Slot::new(Arc::new(alloc), 0);
            let meta = sample.letterbox_into(size, &mut slot.planar_dst(), None)?;
            Ok(DoneSample { meta, slot })
        };
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(run))
            .unwrap_or_else(|_| Err(DataError::Format(format!("panic while sizing sample {index}"))))
    }
}
