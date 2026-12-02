//! Running-statistics snapshot and finiteness checks for non-finite batch rollback (docs/MODEL.md §8.3).

use folo_core::backend::NormReduce;
use folo_core::{DType, Tensor, no_grad};

use crate::Result;
use crate::module::{Mode, Module, TensorKind};

/// Result of preparing a live BatchNorm running-statistics finiteness check without blocking on a GPU device.
#[derive(Debug)]
pub enum LiveFiniteCheck {
    /// Already decided on the host (no buffers, CPU-only, non-finite CPU buffer, or multi-device fallback).
    Ready(bool),
    /// A single device `F32` scalar tensor finite iff every live tracked device buffer is finite.
    DeviceScalar(Tensor),
}

/// Snapshot of a model's floating buffers (BatchNorm running stats) for non-finite batch rollback.
///
/// ```
/// use folo_core::Tensor;
/// use folo_nn::{BatchNorm2d, Forward, RunningStats};
///
/// let bn = BatchNorm2d::new(2);
/// let snap = RunningStats::capture(&bn).unwrap();
/// bn.forward(&Tensor::full([2, 2, 2, 2], f32::NAN)).unwrap();
/// assert!(!RunningStats::all_finite(&bn).unwrap());
/// snap.restore().unwrap();
/// assert!(RunningStats::all_finite(&bn).unwrap());
/// ```
pub struct RunningStats {
    saved: Vec<(Tensor, Tensor)>,
}

impl RunningStats {
    /// Copy every floating buffer of `model`.
    pub fn capture<M: Module + ?Sized>(model: &M) -> Result<Self> {
        Self::capture_filtered(model, BufferFilter::All)
    }

    /// Copy every floating buffer belonging to modules not in eval mode.
    pub fn capture_training<M: Module + ?Sized>(model: &M) -> Result<Self> {
        Self::capture_filtered(model, BufferFilter::TrainingOnly)
    }

    fn capture_filtered<M: Module + ?Sized>(model: &M, filter: BufferFilter) -> Result<Self> {
        let _g = no_grad();
        let (mut saved, mut err) = (Vec::new(), None);
        visit_float_buffers(model, filter, &mut |b| {
            if err.is_none() {
                match allocate_copy(b) {
                    Ok(copy) => saved.push((b.clone(), copy)),
                    Err(e) => err = Some(e),
                }
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
        Ok(Self { saved })
    }

    /// Number of captured buffers.
    pub fn len(&self) -> usize {
        self.saved.len()
    }

    /// True if no buffers were captured.
    pub fn is_empty(&self) -> bool {
        self.saved.is_empty()
    }

    /// Refresh every saved snapshot in place from its live tensor handle.
    pub fn recapture(&mut self) -> Result<()> {
        if self.saved.is_empty() {
            return Ok(());
        }
        let _g = no_grad();
        for (live, copy) in &mut self.saved {
            if copy.shape() == live.shape() && copy.dtype() == live.dtype() && copy.device() == live.device()
            {
                copy_tensor_fast(copy, live)?;
            } else {
                *copy = allocate_copy(live)?;
            }
        }
        Ok(())
    }

    /// Write the saved snapshots back into the model's buffers.
    pub fn restore(&self) -> Result<()> {
        if self.saved.is_empty() {
            return Ok(());
        }
        let _g = no_grad();
        for (live, copy) in &self.saved {
            copy_tensor_fast(live, copy)?;
        }
        Ok(())
    }

    /// Prepare the finiteness check for every live `F32` buffer tracked by this snapshot without blocking on a
    /// single-device GPU readback.
    pub fn prepare_live_finite_check(&self) -> Result<LiveFiniteCheck> {
        let Some(device) = check_cpu_collect_device(self.saved.iter().map(|(live, _)| live))? else {
            return Ok(LiveFiniteCheck::Ready(false));
        };
        if device.is_empty() {
            return Ok(LiveFiniteCheck::Ready(true));
        }
        let dev = device[0].device();
        if device.iter().all(|t| t.device() == dev) {
            return Ok(LiveFiniteCheck::DeviceScalar(device_group_finite_scalar(&device)?));
        }
        Ok(LiveFiniteCheck::Ready(device_f32_all_finite(&device)?))
    }

    /// True if every live `F32` buffer tracked by this snapshot is finite.
    pub fn all_finite_live(&self) -> Result<bool> {
        match self.prepare_live_finite_check()? {
            LiveFiniteCheck::Ready(ok) => Ok(ok),
            LiveFiniteCheck::DeviceScalar(s) => Ok(s.item::<f32>()?.is_finite()),
        }
    }

    /// True if every floating (`F32`) buffer of `model` is finite.
    pub fn all_finite<M: Module + ?Sized>(model: &M) -> Result<bool> {
        Self::all_finite_filtered(model, BufferFilter::All)
    }

    /// True if every floating (`F32`) buffer owned by an eval-mode module in `model` is finite.
    pub fn all_finite_eval<M: Module + ?Sized>(model: &M) -> Result<bool> {
        Self::all_finite_filtered(model, BufferFilter::EvalOnly)
    }

    fn all_finite_filtered<M: Module + ?Sized>(model: &M, filter: BufferFilter) -> Result<bool> {
        let mut bufs = Vec::new();
        visit_float_buffers(model, filter, &mut |b| {
            if b.dtype() == DType::F32 {
                bufs.push(b.clone());
            }
        });
        let Some(device) = check_cpu_collect_device(bufs.iter())? else { return Ok(false) };
        device_f32_all_finite(&device)
    }
}

#[derive(Clone, Copy)]
enum BufferFilter {
    All,
    TrainingOnly,
    EvalOnly,
}

fn visit_float_buffers<M: Module + ?Sized>(model: &M, filter: BufferFilter, f: &mut dyn FnMut(&Tensor)) {
    let include_own = match filter {
        BufferFilter::All => true,
        BufferFilter::TrainingOnly => model.mode().is_none_or(Mode::is_training),
        BufferFilter::EvalOnly => model.mode().is_some_and(|m| !m.is_training()),
    };
    if include_own {
        model.visit_tensors(&mut |_, t, kind| {
            if kind == TensorKind::Buffer && t.dtype().is_float() {
                f(t);
            }
        });
    }
    model.visit_children(&mut |_, child| visit_float_buffers(child, filter, f));
}

/// Check every CPU `F32` buffer immediately (`Ok(None)` if any is non-finite) and collect non-empty device `F32` ones.
fn check_cpu_collect_device<'a>(bufs: impl Iterator<Item = &'a Tensor>) -> Result<Option<Vec<&'a Tensor>>> {
    let mut device = Vec::new();
    for b in bufs {
        if b.dtype() != DType::F32 {
            continue;
        }
        if b.device().is_cpu() {
            if !b.with_f32_slice(|s| s.iter().all(|v| v.is_finite()))? {
                return Ok(None);
            }
        } else if b.numel() > 0 {
            device.push(b);
        }
    }
    Ok(Some(device))
}

fn allocate_copy(src: &Tensor) -> Result<Tensor> {
    let copy = Tensor::zeros_with(src.shape(), src.dtype(), src.device())?;
    copy_tensor_fast(&copy, src)?;
    Ok(copy)
}

fn copy_tensor_fast(dst: &Tensor, src: &Tensor) -> Result<()> {
    if dst.device().is_cpu()
        && src.device().is_cpu()
        && dst.dtype() == DType::F32
        && src.dtype() == DType::F32
        && dst.shape() == src.shape()
        && dst.is_contiguous()
        && src.is_contiguous()
        && !dst.same_storage(src)
    {
        src.with_f32_slice(|s| dst.update_f32(|d| d.copy_from_slice(s)))??;
        return Ok(());
    }
    dst.copy_from(src)?;
    Ok(())
}

fn device_group_finite_scalar(group: &[&Tensor]) -> Result<Tensor> {
    let _g = no_grad();
    if let Some(partials) = Tensor::norm_partials_many(group, NormReduce::AbsMax, None)? {
        return Ok(partials.max_all()?);
    }
    let flat: Vec<Tensor> = group.iter().map(|b| Ok(b.flatten_all()?)).collect::<Result<_>>()?;
    let refs: Vec<&Tensor> = flat.iter().collect();
    Ok(Tensor::cat(&refs, 0)?.mul_scalar(0.0)?.sum_all()?)
}

fn device_f32_all_finite(bufs: &[&Tensor]) -> Result<bool> {
    if bufs.is_empty() {
        return Ok(true);
    }
    let _g = no_grad();
    if let Some(partials) = Tensor::norm_partials_many(bufs, NormReduce::AbsMax, None)? {
        return Ok(partials.max_all()?.item::<f32>()?.is_finite());
    }
    let mut remaining: Vec<&Tensor> = bufs.to_vec();
    while !remaining.is_empty() {
        let dev = remaining[0].device();
        let (group, next): (Vec<_>, Vec<_>) = remaining.into_iter().partition(|t| t.device() == dev);
        remaining = next;
        if !device_group_finite_scalar(&group)?.item::<f32>()?.is_finite() {
            return Ok(false);
        }
    }
    Ok(true)
}
