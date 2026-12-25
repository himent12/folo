//! Fused GPU auxiliary detection losses operating directly on a device [`Assignment`] with zero host sync:
//! - [`iou_quality_loss`]: localization-quality IoU head BCE loss
//! - [`go_lsd_loss`]: GO-LSD DFL self-distillation KL loss

use std::sync::Arc;

use folo_core::{DType, Device, Error, Result, Tensor, no_grad};

use super::{Assignment, Buffers, check_f32, dense, err, gpu, prep_upstream_grad};
use crate::backend::{context_for, dense_buffer};
use crate::context::GpuContext;
use crate::kernels::detect::DetectDesc;
use crate::kernels::detect_aux as k_aux;

/// Maximum supported GO-LSD distillation temperature (`T² <= 1e12` stays strictly finite in `f32`).
const GOLSD_MAX_TEMP: f32 = 1e6;

fn kernel_dtype(dt: DType, op: &'static str) -> Result<crate::DType> {
    match dt {
        DType::F32 => Ok(crate::DType::F32),
        DType::F16 => Ok(crate::DType::F16),
        other => Err(Error::DTypeMismatch { op, expected: DType::F32, got: other }),
    }
}

fn check_stats_and_asg(
    device: Device,
    asg: &Assignment,
    stats: &Tensor,
    need_meta: bool,
    op: &'static str,
) -> Result<()> {
    let d = &asg.desc;
    d.validate().map_err(gpu)?;
    if stats.device() != device {
        return Err(Error::DeviceMismatch { op, lhs: device, rhs: stats.device() });
    }
    if stats.dtype() != DType::F32 {
        return Err(Error::DTypeMismatch { op, expected: DType::F32, got: stats.dtype() });
    }
    if stats.dims() != [12] {
        return Err(err(format!("{op}: stats shape {:?} must be [12]", stats.dims())));
    }
    let check_u32 = |name: &str, t: &Tensor, want: &[usize]| -> Result<()> {
        if t.device() != device {
            return Err(Error::DeviceMismatch { op, lhs: device, rhs: t.device() });
        }
        if t.dtype() != DType::U32 {
            return Err(Error::DTypeMismatch { op, expected: DType::U32, got: t.dtype() });
        }
        if t.dims() != want {
            return Err(err(format!("{op}: assignment.{name} shape {:?} != expected {want:?}", t.dims())));
        }
        Ok(())
    };
    if need_meta {
        check_u32("meta", &asg.meta, &[d.meta_words()])?;
    }
    check_u32("picks", &asg.picks, &[d.b, d.g, d.k, 3])?;
    check_u32("slots", &asg.slots, &[d.b, d.g, d.k, 2])?;
    Ok(())
}

fn zero_connected(input: &Tensor, name: &'static str, op: &'static str) -> Result<Tensor> {
    let dev = input.device();
    let out = Tensor::zeros_with([], DType::F32, dev)?;
    let shape = input.shape().clone();
    let dt = input.dtype();
    Tensor::custom_op(name, &[input], out, move |g| {
        if g.device() != dev {
            return Err(Error::DeviceMismatch { op, lhs: dev, rhs: g.device() });
        }
        Ok(vec![Some(Tensor::zeros_with(&shape, dt, dev)?)])
    })
}

struct IouSaved {
    ctx: GpuContext,
    device: Device,
    desc: DetectDesc,
    scale_num: f32,
    iou_raw: Tensor,
    box_raw: Tensor,
    meta: Tensor,
    picks: Tensor,
    slots: Tensor,
    stats: Tensor,
}

impl IouSaved {
    fn backward(&self, g: &Tensor) -> Result<Vec<Option<Tensor>>> {
        const OP: &str = "folo_gpu::detect::iou_quality_loss";
        let d = &self.desc;
        let (_g, gbuf) = prep_upstream_grad(g, self.device, OP)?;
        let buf = |t: &Tensor| dense_buffer(t).ok_or_else(|| err("saved IoU tensor is not dense"));
        let iou_dt = self.iou_raw.dtype();
        let iou_kdt = kernel_dtype(iou_dt, OP)?;
        let box_kdt = kernel_dtype(self.box_raw.dtype(), OP)?;
        let bufs = Buffers { ctx: self.ctx.clone(), device: self.device };
        let (d_iou, d_iou_b) = bufs.alloc(iou_dt, &[d.b, 1, d.a], true)?;
        k_aux::iou_backward(
            &self.ctx,
            d,
            &buf(&self.iou_raw)?,
            &buf(&self.box_raw)?,
            &buf(&self.meta)?,
            &buf(&self.picks)?,
            &buf(&self.slots)?,
            &buf(&self.stats)?,
            &gbuf,
            &d_iou_b,
            iou_kdt,
            box_kdt,
            self.scale_num,
        )
        .map_err(gpu)?;
        Ok(vec![Some(d_iou), None, None, None, None, None])
    }
}

/// Fused GPU localization-quality IoU head BCE loss directly on a device [`Assignment`] (zero host sync).
///
/// - `iou_raw`: `[B, 1, A]` (`F32` or `F16`, differentiable; computed in `F32`).
/// - `box_raw`: `[B, 4·reg_max, A]` (`F32` or `F16`, strictly detached under `no_grad`).
/// - `asg`: matching TAL-unique device [`Assignment`] from [`super::detection_loss_with_assignment`] or
///   [`super::assign`] (each active positive slot `SLOT[2*s + 1] == 1` owns a unique `(b, a)` with
///   `a < A`, which makes backward's direct stores race-free).
/// - `stats`: `[12]` `F32` [`super::DeviceLoss::stats`] tensor (`stats[7] = max(Σ t, 1.0)`).
/// - `gain`: finite non-negative loss weight.
///
/// Returns a rank-0 `F32` loss tensor scaled by `B · gain / max(Σ t, 1.0)`. When `gain == 0.0` or
/// `asg.desc.slots() == 0`, validates all arguments and returns a graph-connected `F32` scalar zero
/// with exact zero gradient on `iou_raw`.
pub fn iou_quality_loss(
    iou_raw: &Tensor,
    box_raw: &Tensor,
    asg: &Assignment,
    stats: &Tensor,
    gain: f32,
) -> Result<Tensor> {
    const OP: &str = "folo_gpu::detect::iou_quality_loss";
    check_f32("gain", gain, gain >= 0.0, ">= 0")?;
    let device = iou_raw.device();
    if box_raw.device() != device {
        return Err(Error::DeviceMismatch { op: OP, lhs: device, rhs: box_raw.device() });
    }
    let ctx = context_for(device).ok_or_else(|| err(format!("{device} is not a folo-gpu device")))?;
    let _ = kernel_dtype(iou_raw.dtype(), OP)?;
    let _ = kernel_dtype(box_raw.dtype(), OP)?;
    check_stats_and_asg(device, asg, stats, true, OP)?;
    let d = &asg.desc;
    let (b, c_iou, a) = iou_raw
        .dims3()
        .map_err(|_| err(format!("iou_quality_loss: iou_raw {:?} must be [B, 1, A]", iou_raw.dims())))?;
    if (b, c_iou, a) != (d.b, 1, d.a) {
        return Err(err(format!(
            "iou_quality_loss: iou_raw {:?} does not match assignment [{}, 1, {}]",
            iou_raw.dims(),
            d.b,
            d.a
        )));
    }
    if box_raw.dims() != [d.b, 4 * d.reg_max, d.a] {
        return Err(err(format!(
            "iou_quality_loss: box_raw {:?} does not match assignment [{}, {}, {}]",
            box_raw.dims(),
            d.b,
            4 * d.reg_max,
            d.a
        )));
    }
    if gain == 0.0 || d.slots() == 0 {
        return zero_connected(iou_raw, "det_iou_zero_gpu", OP);
    }

    let no_f16 = !ctx.caps().shader_f16;
    let iou_in =
        if no_f16 && iou_raw.dtype() == DType::F16 { iou_raw.to_dtype(DType::F32)? } else { iou_raw.clone() };
    let box_in = {
        let _g = no_grad();
        if no_f16 && box_raw.dtype() == DType::F16 {
            box_raw.detach().to_dtype(DType::F32)?
        } else {
            box_raw.detach()
        }
    };

    let (iou_t, iou_b) = dense(&iou_in)?;
    let (box_t, box_b) = dense(&box_in)?;
    let (stats_t, stats_b) = dense(stats)?;
    let raw =
        |t: &Tensor, name| dense_buffer(t).ok_or_else(|| err(format!("assignment.{name} is not dense")));
    let (meta_b, pick_b, slot_b) =
        (raw(&asg.meta, "meta")?, raw(&asg.picks, "picks")?, raw(&asg.slots, "slots")?);
    let iou_kdt = kernel_dtype(iou_t.dtype(), OP)?;
    let box_kdt = kernel_dtype(box_t.dtype(), OP)?;

    let bufs = Buffers { ctx: ctx.clone(), device };
    let (terms, terms_b) = bufs.alloc(DType::F32, &[d.slots()], false)?;
    let (total, total_b) = bufs.alloc(DType::F32, &[], false)?;
    let scale_num = ((d.b as f64) * f64::from(gain)) as f32;
    k_aux::iou_forward(&ctx, d, &iou_b, &box_b, &meta_b, &pick_b, &slot_b, &terms_b, iou_kdt, box_kdt)
        .map_err(gpu)?;
    k_aux::aux_reduce(&ctx, d.slots(), scale_num, &terms_b, &stats_b, &total_b).map_err(gpu)?;
    drop(terms);

    let saved = Arc::new(IouSaved {
        ctx,
        device,
        desc: *d,
        scale_num,
        iou_raw: iou_t,
        box_raw: box_t.clone(),
        meta: asg.meta.clone(),
        picks: asg.picks.clone(),
        slots: asg.slots.clone(),
        stats: stats_t.clone(),
    });
    Tensor::custom_op(
        "det_iou_loss_gpu",
        &[&iou_in, &box_t, &asg.meta, &asg.picks, &asg.slots, &stats_t],
        total,
        move |g| saved.backward(g),
    )
}

struct GolsdSaved {
    ctx: GpuContext,
    device: Device,
    desc: DetectDesc,
    inv_temp: f32,
    bwd_scale_num: f32,
    early_box: Tensor,
    final_box: Tensor,
    picks: Tensor,
    slots: Tensor,
    stats: Tensor,
}

impl GolsdSaved {
    fn backward(&self, g: &Tensor) -> Result<Vec<Option<Tensor>>> {
        const OP: &str = "folo_gpu::detect::go_lsd_loss";
        let d = &self.desc;
        let (_g, gbuf) = prep_upstream_grad(g, self.device, OP)?;
        let buf = |t: &Tensor| dense_buffer(t).ok_or_else(|| err("saved GO-LSD tensor is not dense"));
        let early_dt = self.early_box.dtype();
        let early_kdt = kernel_dtype(early_dt, OP)?;
        let final_kdt = kernel_dtype(self.final_box.dtype(), OP)?;
        let bufs = Buffers { ctx: self.ctx.clone(), device: self.device };
        let (d_early, d_early_b) = bufs.alloc(early_dt, &[d.b, 4 * d.reg_max, d.a], true)?;
        k_aux::golsd_backward(
            &self.ctx,
            d,
            &buf(&self.early_box)?,
            &buf(&self.final_box)?,
            &buf(&self.picks)?,
            &buf(&self.slots)?,
            &buf(&self.stats)?,
            &gbuf,
            &d_early_b,
            early_kdt,
            final_kdt,
            self.inv_temp,
            self.bwd_scale_num,
        )
        .map_err(gpu)?;
        Ok(vec![Some(d_early), None, None, None, None])
    }
}

/// Fused GPU GO-LSD self-distillation KL loss directly on a device [`Assignment`] (zero host sync).
///
/// - `early_box_raw`: `[B, 4·reg_max, A]` (`F32` or `F16`, differentiable; computed in `F32`).
/// - `final_box_raw`: `[B, 4·reg_max, A]` (`F32` or `F16`, strictly detached under `no_grad`).
/// - `asg`: matching TAL-unique device [`Assignment`] from [`super::detection_loss_with_assignment`] or
///   [`super::assign`] (each active positive slot `SLOT[2*s + 1] == 1` owns a unique `(b, a)` with
///   `a < A`, which makes backward's direct stores race-free).
/// - `stats`: `[12]` `F32` [`super::DeviceLoss::stats`] tensor (`stats[7] = max(Σ t, 1.0)`).
/// - `temp`: finite temperature `T ∈ (0, 1e6]` with finite `1 / T`.
/// - `weight`: finite non-negative loss weight.
///
/// Returns a rank-0 `F32` loss tensor scaled by `B · weight · T² / (4 · max(Σ t, 1.0))`. When
/// `weight == 0.0` or `asg.desc.slots() == 0`, validates all arguments and returns a graph-connected
/// `F32` scalar zero with exact zero gradient on `early_box_raw` and `None` on `final_box_raw`.
pub fn go_lsd_loss(
    early_box_raw: &Tensor,
    final_box_raw: &Tensor,
    asg: &Assignment,
    stats: &Tensor,
    temp: f32,
    weight: f32,
) -> Result<Tensor> {
    const OP: &str = "folo_gpu::detect::go_lsd_loss";
    check_f32("weight", weight, weight >= 0.0, ">= 0")?;
    let temp_ok = temp > 0.0 && temp <= GOLSD_MAX_TEMP && (1.0 / temp).is_finite();
    check_f32("temp", temp, temp_ok, "in (0, 1e6] with finite 1/temp")?;
    let device = early_box_raw.device();
    if final_box_raw.device() != device {
        return Err(Error::DeviceMismatch { op: OP, lhs: device, rhs: final_box_raw.device() });
    }
    let ctx = context_for(device).ok_or_else(|| err(format!("{device} is not a folo-gpu device")))?;
    let _ = kernel_dtype(early_box_raw.dtype(), OP)?;
    let _ = kernel_dtype(final_box_raw.dtype(), OP)?;
    check_stats_and_asg(device, asg, stats, false, OP)?;
    let d = &asg.desc;
    let want = [d.b, 4 * d.reg_max, d.a];
    if early_box_raw.dims() != want {
        return Err(err(format!(
            "go_lsd_loss: early_box_raw {:?} does not match assignment {want:?}",
            early_box_raw.dims()
        )));
    }
    if final_box_raw.dims() != want {
        return Err(err(format!(
            "go_lsd_loss: final_box_raw {:?} does not match assignment {want:?}",
            final_box_raw.dims()
        )));
    }
    if weight == 0.0 || d.slots() == 0 {
        return zero_connected(early_box_raw, "det_golsd_zero_gpu", OP);
    }

    let no_f16 = !ctx.caps().shader_f16;
    let early_in = if no_f16 && early_box_raw.dtype() == DType::F16 {
        early_box_raw.to_dtype(DType::F32)?
    } else {
        early_box_raw.clone()
    };
    let final_in = {
        let _g = no_grad();
        if no_f16 && final_box_raw.dtype() == DType::F16 {
            final_box_raw.detach().to_dtype(DType::F32)?
        } else {
            final_box_raw.detach()
        }
    };

    let (early_t, early_b) = dense(&early_in)?;
    let (final_t, final_b) = dense(&final_in)?;
    let (stats_t, stats_b) = dense(stats)?;
    let raw =
        |t: &Tensor, name| dense_buffer(t).ok_or_else(|| err(format!("assignment.{name} is not dense")));
    let (pick_b, slot_b) = (raw(&asg.picks, "picks")?, raw(&asg.slots, "slots")?);
    let early_kdt = kernel_dtype(early_t.dtype(), OP)?;
    let final_kdt = kernel_dtype(final_t.dtype(), OP)?;

    let bufs = Buffers { ctx: ctx.clone(), device };
    let (terms, terms_b) = bufs.alloc(DType::F32, &[d.slots()], false)?;
    let (total, total_b) = bufs.alloc(DType::F32, &[], false)?;
    let inv_temp = 1.0 / temp;
    let fwd_scale_num = ((d.b as f64) * f64::from(weight) * f64::from(temp) * f64::from(temp) / 4.0) as f32;
    let bwd_scale_num = ((d.b as f64) * f64::from(weight) * f64::from(temp) / 4.0) as f32;
    k_aux::golsd_forward(
        &ctx, d, &early_b, &final_b, &pick_b, &slot_b, &terms_b, early_kdt, final_kdt, inv_temp,
    )
    .map_err(gpu)?;
    k_aux::aux_reduce(&ctx, d.slots(), fwd_scale_num, &terms_b, &stats_b, &total_b).map_err(gpu)?;
    drop(terms);

    let saved = Arc::new(GolsdSaved {
        ctx,
        device,
        desc: *d,
        inv_temp,
        bwd_scale_num,
        early_box: early_t,
        final_box: final_t.clone(),
        picks: asg.picks.clone(),
        slots: asg.slots.clone(),
        stats: stats_t.clone(),
    });
    Tensor::custom_op(
        "det_golsd_loss_gpu",
        &[&early_in, &final_t, &asg.picks, &asg.slots, &stats_t],
        total,
        move |g| saved.backward(g),
    )
}
