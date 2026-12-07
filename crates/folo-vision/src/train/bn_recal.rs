//! EMA BatchNorm running-statistics recalibration on clean (non-mosaic) batches.
//!
//! During training, EMA weights lag behind the live model across mosaic-augmented epochs, so the EMA
//! shadow model's BatchNorm `running_mean` and `running_var` can drift from both the EMA weights and
//! the clean evaluation image distribution. Recalibrating them via an exact cumulative moving average
//! over clean letterboxed training batches updates ONLY `running_mean` and `running_var` (leaving all
//! weights, γ, and β untouched), works on both CPU and GPU (including AMP-trained models in `f32` eval),
//! and restores the pre-recalibration snapshot if any statistic becomes non-finite.

use std::sync::Arc;

use folo_core::{DType, Tensor, no_grad};
use folo_data::{DataLoader, Dataset, LoaderConfig};
use folo_nn::{BatchNorm2d, Module, RunningStats};

use super::{BatchSource, feed};
use crate::error::{Error, Result};
use crate::model::Detector;
use crate::val::batch_tensor;

/// Summary of an EMA BatchNorm recalibration pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BnRecalReport {
    /// Number of [`BatchNorm2d`] layers recalibrated.
    pub layers: usize,
    /// Number of clean batches processed.
    pub batches: usize,
    /// Number of images processed across those batches.
    pub images: usize,
    /// `true` if any updated running statistic was non-finite and the previous snapshot was restored.
    pub restored_on_nonfinite: bool,
}

struct BnSlot {
    running_mean: Tensor,
    running_var: Tensor,
    zero: Tensor,
    acc_mean: Tensor,
    acc_var: Tensor,
    momentum: f64,
}

struct RestoreEval<'a>(&'a Detector);

impl Drop for RestoreEval<'_> {
    fn drop(&mut self) {
        self.0.eval();
    }
}

/// Recalibrate every [`BatchNorm2d`] layer's `running_mean` and `running_var` inside `model` using an
/// exact cumulative moving average over up to `max_batches` clean (non-mosaic, letterboxed) batches from
/// `dataset`.
///
/// Updates ONLY `running_mean` and `running_var` (weights, γ, and β are untouched), runs strictly in
/// `no_grad` + `F32` on `model.device()` (CPU or GPU), always restores `model` to eval mode, and rolls
/// back to the pre-recalibration BN snapshot if any updated statistic is non-finite or an error occurs.
pub fn recalibrate_bn_stats(
    model: &Detector,
    dataset: Arc<dyn Dataset>,
    imgsz: u32,
    batch_size: usize,
    workers: usize,
    seed: u64,
    max_batches: usize,
) -> Result<BnRecalReport> {
    if max_batches == 0 || dataset.is_empty() {
        return Ok(BnRecalReport { layers: 0, batches: 0, images: 0, restored_on_nonfinite: false });
    }
    if model.is_fused() {
        return Err(Error::Config("cannot recalibrate BatchNorm statistics on a fused model".into()));
    }

    let mut slots = Vec::new();
    let mut collect_err: Option<Error> = None;
    model.for_each_module(&mut |_, m| {
        if collect_err.is_some() {
            return;
        }
        let Some(bn) = (m as &dyn std::any::Any).downcast_ref::<BatchNorm2d>() else {
            return;
        };
        if !(bn.momentum.is_finite() && bn.momentum > 0.0) {
            return;
        }
        let make = || -> Result<BnSlot> {
            let (shape, dev) = (bn.running_mean.shape(), bn.running_mean.device());
            Ok(BnSlot {
                running_mean: bn.running_mean.clone(),
                running_var: bn.running_var.clone(),
                zero: Tensor::zeros_with(shape, DType::F32, dev)?,
                acc_mean: Tensor::zeros_with(shape, DType::F32, dev)?,
                acc_var: Tensor::zeros_with(shape, DType::F32, dev)?,
                momentum: bn.momentum,
            })
        };
        match make() {
            Ok(slot) => slots.push(slot),
            Err(e) => collect_err = Some(e),
        }
    });
    if let Some(e) = collect_err {
        return Err(e);
    }
    if slots.is_empty() {
        return Ok(BnRecalReport { layers: 0, batches: 0, images: 0, restored_on_nonfinite: false });
    }

    let snapshot = RunningStats::capture(model)?;
    let _eval_guard = RestoreEval(model);

    let device = model.device();
    let ctx = folo_gpu::context_for(device);
    let loader = DataLoader::new(
        dataset,
        LoaderConfig {
            batch_size: batch_size.max(1),
            imgsz,
            workers,
            shuffle: true,
            drop_last: false,
            seed,
            augment: None,
            epochs: 1,
            prefetch_batches: 2,
            u8_images: ctx.is_some(),
            cache: folo_data::CacheMode::None,
            multi_scale: 0.0,
        },
    )?;

    // Switch to training mode so every BatchNorm2d computes batch mean / unbiased variance (and both o2m
    // and o2o head branches execute when present). `_eval_guard` restores eval mode unconditionally.
    model.train();
    let _no_grad = no_grad();

    let run_res = (|| -> Result<(usize, usize)> {
        let mut source: BatchSource = match ctx.clone() {
            Some(c) => Box::new(feed::Feeder::new(loader.epoch(0), c)?.map(|r| r.map(|(b, s)| (b, Some(s))))),
            None => Box::new(loader.epoch(0).map(|r| r.map(|b| (b, None)).map_err(Error::from))),
        };
        let (mut batches, mut images) = (0usize, 0usize);
        for item in source.by_ref().take(max_batches) {
            let (mut batch, staged) = item?;
            let n = batch.len();
            if n == 0 {
                continue;
            }
            let x = match (&ctx, staged) {
                (Some(c), Some(st)) => feed::staged_tensor_as(c, device, &st, batch.shape, DType::F32)?,
                _ => batch_tensor(&mut batch, device, DType::F32)?,
            };
            // Starting from 0, one BN training step writes `momentum * batch_mean` and
            // `momentum * batch_unbiased_var` on both CPU and GPU without mutating `bn.momentum`.
            for s in &slots {
                s.running_mean.copy_from(&s.zero)?;
                s.running_var.copy_from(&s.zero)?;
            }
            let _out = model.forward(&x)?;
            drop(x);
            let w = n as f32;
            for s in &slots {
                s.acc_mean.add_scaled_assign(&s.running_mean, w)?;
                s.acc_var.add_scaled_assign(&s.running_var, w)?;
            }
            batches += 1;
            images += n;
        }
        if images > 0 {
            for s in &slots {
                let inv = (1.0 / (images as f64 * s.momentum)) as f32;
                s.running_mean.copy_from(&s.acc_mean)?;
                s.running_mean.mul_scalar_assign(inv)?;
                s.running_var.copy_from(&s.acc_var)?;
                s.running_var.mul_scalar_assign(inv)?;
            }
        }
        Ok((batches, images))
    })();

    let (batches, images) = match run_res {
        Ok(counts) => counts,
        Err(e) => {
            snapshot.restore()?;
            return Err(e);
        }
    };

    if images == 0 {
        snapshot.restore()?;
        return Ok(BnRecalReport {
            layers: slots.len(),
            batches: 0,
            images: 0,
            restored_on_nonfinite: false,
        });
    }

    let finite = match RunningStats::all_finite(model) {
        Ok(f) => f,
        Err(e) => {
            snapshot.restore()?;
            return Err(e.into());
        }
    };
    if !finite {
        snapshot.restore()?;
        return Ok(BnRecalReport { layers: slots.len(), batches, images, restored_on_nonfinite: true });
    }

    Ok(BnRecalReport { layers: slots.len(), batches, images, restored_on_nonfinite: false })
}
