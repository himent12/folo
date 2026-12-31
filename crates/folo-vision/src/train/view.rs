//! The part of the dataset a run trains on: [`TrainConfig::classes`], [`TrainConfig::single_cls`] and
//! [`TrainConfig::fraction`], applied with a [`DatasetView`] before anything looks at the data.

use std::sync::Arc;

use folo_data::{ClassMap, DatasetView, RamCache};

use super::{TrainConfig, TrainData};
use crate::error::Result;

/// The data given to a trainer.
pub(super) enum Source {
    /// The dataset as the caller has it.
    Whole(TrainData),
    /// [`view`] made it, once for all workers of a local swarm, which may also share a RAM cache.
    View(TrainData, Option<Arc<RamCache>>),
}

impl Source {
    pub(super) fn resolve(self, cfg: &TrainConfig) -> Result<(TrainData, Option<Arc<RamCache>>)> {
        match self {
            Source::Whole(data) => Ok((view(cfg, data)?, None)),
            Source::View(data, ram) => Ok((data, ram)),
        }
    }
}

/// `data` with the classes and the training images that `cfg` selects. Unchanged when it selects everything.
pub(super) fn view(cfg: &TrainConfig, mut data: TrainData) -> Result<TrainData> {
    if cfg.fraction != 1.0 {
        data.train = Arc::new(DatasetView::new(data.train).with_fraction(cfg.fraction, cfg.seed)?);
    }
    if cfg.classes.is_some() || cfg.single_cls {
        let map = ClassMap::new(&data.classes, cfg.classes.as_deref(), cfg.single_cls)?;
        for split in [&mut data.train, &mut data.val] {
            *split = Arc::new(DatasetView::new(split.clone()).with_classes(&map)?);
        }
        data.classes = map.names().to_vec();
    }
    Ok(data)
}

/// What the view of `cfg` leaves of the dataset, for the log.
pub(super) fn summary(cfg: &TrainConfig, data: &TrainData) -> Option<String> {
    let mut parts = Vec::new();
    if cfg.fraction != 1.0 {
        parts.push(format!("{} training images (fraction {})", data.train.len(), cfg.fraction));
    }
    if let Some(list) = &cfg.classes {
        parts.push(format!("the classes {}", list.join(", ")));
    }
    if cfg.single_cls {
        parts.push("all boxes as one class".into());
    }
    if parts.is_empty() {
        return None;
    }
    let empty = (0..data.train.len()).filter(|&i| data.train.boxes(i).is_empty()).count();
    Some(format!(
        "training on a part of the dataset: {}; {empty} training images have no box",
        parts.join(", ")
    ))
}
