//! EMA BatchNorm running-statistics recalibration on clean (non-mosaic) batches.
//!
//! During training, EMA weights lag behind the live model across mosaic-augmented epochs, so the EMA
//! shadow model's BatchNorm `running_mean` and `running_var` can drift from both the EMA weights and
//! the clean evaluation image distribution. Recalibrating them via an exact cumulative moving average
//! over clean letterboxed training batches updates ONLY `running_mean` and `running_var` (leaving all
//! weights, γ, and β untouched), works on both CPU and GPU (including AMP-trained models in `f32` eval),
//! and restores the pre-recalibration snapshot if any statistic becomes non-finite.
//!
//! Interaction with BatchNorm-freezing schedules in [`super::Trainer`]:
//! - When `bn_freeze_close_mosaic` freezes every BatchNorm layer during closed-mosaic epochs, the
//!   trainer skips EMA BatchNorm recalibration on those epochs so EMA stats stay aligned with the
//!   frozen affine transforms the weights co-adapted to.
//! - While `epoch < freeze_backbone_epochs`, the trainer invokes `recalibrate_bn_stats_with_options`
//!   with `freeze_backbone = true`, keeping `backbone.*` in eval mode so frozen backbone BatchNorm stats
//!   remain untouched and only non-backbone (`neck.*` / `head.*`) BatchNorm layers are recalibrated.

use std::sync::Arc;

use folo_core::{DType, Tensor, no_grad};
use folo_data::{DataLoader, Dataset, LoaderConfig};
use folo_nn::{BatchNorm2d, Module, RunningStats};

use super::feed;
use crate::error::{Error, Result};
use crate::model::Detector;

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

/// Options for [`recalibrate_bn_stats_with_options`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BnRecalOptions {
    pub(super) imgsz: u32,
    pub(super) batch_size: usize,
    pub(super) workers: usize,
    pub(super) seed: u64,
    pub(super) max_batches: usize,
    pub(super) freeze_backbone: bool,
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
    recalibrate_bn_stats_with_options(
        model,
        dataset,
        BnRecalOptions { imgsz, batch_size, workers, seed, max_batches, freeze_backbone: false },
    )
}

/// Like [`recalibrate_bn_stats`], optionally keeping `backbone.*` in eval mode
/// (`opts.freeze_backbone = true`) so frozen backbone BatchNorm running statistics remain untouched and
/// only non-backbone (`neck.*` and `head.*`) BatchNorm layers are recalibrated against eval-mode
/// backbone features.
pub(super) fn recalibrate_bn_stats_with_options(
    model: &Detector,
    dataset: Arc<dyn Dataset>,
    opts: BnRecalOptions,
) -> Result<BnRecalReport> {
    if opts.max_batches == 0 || dataset.is_empty() {
        return Ok(BnRecalReport { layers: 0, batches: 0, images: 0, restored_on_nonfinite: false });
    }
    if model.is_fused() {
        return Err(Error::Config("cannot recalibrate BatchNorm statistics on a fused model".into()));
    }

    let _eval_guard = RestoreEval(model);
    // Switch to training mode so active BatchNorm2d layers compute batch mean / unbiased variance (and
    // both o2m and o2o head branches execute when present). When `opts.freeze_backbone` is true, keep
    // `backbone.*` in eval mode so frozen backbone BN running stats stay untouched and downstream
    // neck/head layers observe eval-mode backbone features. `_eval_guard` restores eval mode unconditionally.
    model.train();
    if opts.freeze_backbone {
        model.eval_backbone();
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
        if !bn.is_training() || !(bn.momentum.is_finite() && bn.momentum > 0.0) {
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

    let snapshot = RunningStats::capture_training(model)?;

    let device = model.device();
    let ctx = folo_gpu::context_for(device);
    let loader = DataLoader::new(
        dataset,
        LoaderConfig {
            batch_size: opts.batch_size.max(1),
            imgsz: opts.imgsz,
            workers: opts.workers,
            shuffle: true,
            drop_last: false,
            seed: opts.seed,
            augment: None,
            epochs: 1,
            prefetch_batches: 2,
            u8_images: ctx.is_some(),
            cache: folo_data::CacheMode::None,
            cache_dir: None,
            multi_scale: 0.0,
            multi_scale_interval: 1,
            rect: false,
            repeat_factor_t: 0.0,
            vfm: None,
            vfm_p4: false,
            vfm_p3: false,
        },
    )?;

    let _no_grad = no_grad();

    let run_res = (|| -> Result<(usize, usize)> {
        let mut source = feed::batch_source(loader.epoch(0), device)?;
        let (mut batches, mut images) = (0usize, 0usize);
        for item in source.by_ref().take(opts.max_batches) {
            let (mut batch, staged) = item?;
            let n = batch.len();
            if n == 0 {
                continue;
            }
            let x = feed::load_batch_tensor(ctx.as_ref(), device, &mut batch, staged, DType::F32)?;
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

    let (batches, images, finite) =
        match run_res.and_then(|(b, i)| Ok((b, i, i > 0 && snapshot.all_finite_live()?))) {
            Ok(v) => v,
            Err(e) => {
                snapshot.restore()?;
                return Err(e);
            }
        };
    if images == 0 || !finite {
        snapshot.restore()?;
    }
    Ok(BnRecalReport { layers: slots.len(), batches, images, restored_on_nonfinite: images > 0 && !finite })
}
