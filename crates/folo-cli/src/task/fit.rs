//! What classification and oriented boxes share: the settings of `folo_vision`'s trainers that take a [`FitConfig`],
//! their loop over the batches of an epoch, which depth uses too, and the input of their models.

use folo_core::{Device, Tensor};
use folo_data::dataset::image_to_chw;
use folo_data::{AugmentConfig, DataError, Image};
use folo_nn::optim::OptimKind;
use folo_vision::TrainConfig;
use folo_vision::obb::FitConfig;
use folo_vision::train::f32_decimal;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::setup;
use crate::bench::usage_err;
use crate::cli::{OptimizerArg, TrainArgs};
use crate::engine::engine_error;
use crate::output::CliError;

/// The `folo train` flags of both tasks, besides those of every task.
pub(super) const TRAIN_FLAGS: [&str; 2] = ["cos_lr", "hsv"];

/// The settings of a run, as in the `train` object of its `config.json`. `T` holds those of the task.
#[derive(Serialize, Deserialize)]
pub(super) struct Settings<T> {
    pub(super) batch: usize,
    pub(super) imgsz: u32,
    pub(super) seed: u64,
    #[serde(flatten)]
    pub(super) fit: FitConfig,
    #[serde(flatten)]
    pub(super) task: T,
}

impl<T: Serialize + DeserializeOwned> Settings<T> {
    /// The settings of the flags and of `--set`. `example` is a `--set` that works.
    pub(super) fn of(
        args: &TrainArgs,
        name: &str,
        imgsz: u32,
        task: T,
        example: &str,
    ) -> Result<Self, CliError> {
        let fit = FitConfig {
            epochs: args.epochs,
            optimizer: match args.optimizer {
                OptimizerArg::Auto | OptimizerArg::Musgd => OptimKind::MuSgd,
                OptimizerArg::Sgd => OptimKind::Sgd,
                OptimizerArg::Adamw => OptimKind::AdamW,
            },
            lr0: f32_decimal(args.lr0),
            lrf: args.lrf,
            cosine: args.cos_lr,
            warmup_epochs: args.warmup_epochs,
            ..FitConfig::default()
        };
        let settings = Settings { batch: setup::batch_size(args, name)?, imgsz, seed: args.seed, fit, task };
        let settings: Self = setup::apply_sets(settings.json(), &args.set, example)?;
        // The detection trainer knows the range of each setting.
        settings.as_detector(args.patience).validate().map_err(|e| engine_error("train", e))?;
        Ok(settings)
    }

    pub(super) fn json(&self) -> Value {
        serde_json::to_value(self).expect("the settings serialize")
    }

    /// The settings as those of a detector's run, for its checks and warnings. The loaders check the augmentation.
    pub(super) fn as_detector(&self, patience: u32) -> TrainConfig {
        let fit = &self.fit;
        TrainConfig {
            epochs: fit.epochs,
            batch: self.batch,
            // 0 updates the weights after every batch, as 1 does.
            nbs: fit.nominal_batch.max(1),
            imgsz: self.imgsz,
            lr0: fit.lr0,
            lrf: fit.lrf,
            momentum: fit.momentum,
            weight_decay: fit.weight_decay,
            warmup_epochs: fit.warmup_epochs,
            warmup_bias_lr: fit.warmup_bias_lr,
            clip_grad_norm: fit.clip_grad_norm,
            patience,
            seed: self.seed,
            augment: AugmentConfig::default(),
            ..Default::default()
        }
    }
}

/// The three gains of `--hsv`.
pub(super) fn hsv(args: &TrainArgs) -> Result<[f32; 3], CliError> {
    args.hsv.as_slice().try_into().map_err(|_| {
        usage_err(format!("--hsv takes three gains h,s,v (e.g. 0.015,0.7,0.4), got {}", args.hsv.len()))
    })
}

/// The error of a dataset or a loader's settings, for `map_err` in `folo <command>`.
pub(super) fn data_error(command: &str) -> impl Fn(DataError) -> CliError + '_ {
    move |e| {
        let e = match e {
            // The loaders check the augmentation, which is a setting of the run and no part of the dataset.
            DataError::Config(reason) => folo_vision::Error::Config(reason),
            e => e.into(),
        };
        engine_error(command, e)
    }
}

/// Learns from the batches of an epoch with `step`, which returns the images of a batch and its loss terms. Returns the
/// mean terms over all images, or `None` when `go_on` says to stop.
pub(super) fn mean_losses<B, const N: usize>(
    batches: impl Iterator<Item = folo_data::Result<B>>,
    go_on: &mut dyn FnMut(usize) -> bool,
    mut step: impl FnMut(B) -> folo_vision::Result<(usize, [f32; N])>,
) -> folo_vision::Result<Option<[f32; N]>> {
    let (mut sums, mut images) = ([0.0; N], 0);
    for (i, batch) in batches.enumerate() {
        let (n, terms) = step(batch?)?;
        sums.iter_mut().zip(terms).for_each(|(sum, term)| *sum += n as f64 * f64::from(term));
        images += n;
        if !go_on(i + 1) {
            return Ok(None);
        }
    }
    Ok(Some(sums.map(|sum| (sum / images.max(1) as f64) as f32)))
}

/// Images of `size` by `size` pixels as the input of a model on `device`.
pub(super) fn input(images: &[Image], size: u32, device: Device) -> folo_vision::Result<Tensor> {
    let side = size as usize;
    let planes: Vec<f32> = images.iter().flat_map(image_to_chw).collect();
    Ok(Tensor::from_vec(planes, [images.len(), 3, side, side])?.to_device(device)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn losses_are_means_over_images() {
        let mean = |stop: usize| {
            let batches = [(3, 1.0), (1, 5.0)].into_iter().map(Ok);
            let mut go_on = |done: usize| done != stop;
            mean_losses(batches, &mut go_on, |(n, loss)| Ok((n, [loss, 2.0 * loss]))).unwrap()
        };
        assert_eq!(mean(9), Some([2.0, 4.0]));
        assert_eq!(mean(1), None);
    }
}
