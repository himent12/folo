//! Fused GPU auxiliary detection losses operating directly on a device [`Assignment`] with zero host sync:
//! - [`iou_quality_loss`]: localization-quality IoU head BCE loss
//! - [`go_lsd_loss`]: GO-LSD DFL self-distillation KL loss

use std::sync::Arc;

use folo_core::{DType, Device, Error, Result, Tensor};

use super::{
    Assignment, Buffers, check_asg_tensors, check_f32, dense, err, float_kdt, gpu, prep_f16_in,
    prep_upstream_grad, saved_buf, zero_connected,
};
use crate::backend::context_for;
use crate::context::GpuContext;
use crate::kernels::detect::DetectDesc;
use crate::kernels::detect_aux as k_aux;

/// Maximum supported GO-LSD distillation temperature (`T² <= 1e12` stays strictly finite in `f32`).
const GOLSD_MAX_TEMP: f32 = 1e6;

#[derive(Clone, Copy)]
enum AuxKind {
    Iou,
    Golsd { inv_temp: f32 },
}

struct AuxSaved {
    ctx: GpuContext,
    device: Device,
    desc: DetectDesc,
    kind: AuxKind,
    bwd_scale_num: f32,
    first: Tensor,
    second: Tensor,
    meta: Option<Tensor>,
    picks: Tensor,
    slots: Tensor,
    stats: Tensor,
}

impl AuxSaved {
    fn backward(&self, g: &Tensor) -> Result<Vec<Option<Tensor>>> {
        let is_iou = matches!(self.kind, AuxKind::Iou);
        let op = if is_iou { "folo_gpu::detect::iou_quality_loss" } else { "folo_gpu::detect::go_lsd_loss" };
        let d = &self.desc;
        let (_g, gbuf) = prep_upstream_grad(g, self.device, op)?;
        let buf = |t: &Tensor| saved_buf(t, "saved aux loss tensor is not dense");
        let (dt0, kdt0, kdt1) =
            (self.first.dtype(), float_kdt(self.first.dtype(), op)?, float_kdt(self.second.dtype(), op)?);
        let bufs = Buffers { ctx: self.ctx.clone(), device: self.device };
        let shape = if is_iou { [d.b, 1, d.a] } else { [d.b, 4 * d.reg_max, d.a] };
        let (d_out, d_out_b) = bufs.alloc(dt0, &shape, true)?;
        match self.kind {
            AuxKind::Iou => k_aux::iou_backward(
                &self.ctx,
                d,
                &buf(&self.first)?,
                &buf(&self.second)?,
                &buf(self.meta.as_ref().expect("iou saves meta"))?,
                &buf(&self.picks)?,
                &buf(&self.slots)?,
                &buf(&self.stats)?,
                &gbuf,
                &d_out_b,
                kdt0,
                kdt1,
                self.bwd_scale_num,
            ),
            AuxKind::Golsd { inv_temp } => k_aux::golsd_backward(
                &self.ctx,
                d,
                &buf(&self.first)?,
                &buf(&self.second)?,
                &buf(&self.picks)?,
                &buf(&self.slots)?,
                &buf(&self.stats)?,
                &gbuf,
                &d_out_b,
                kdt0,
                kdt1,
                inv_temp,
                self.bwd_scale_num,
            ),
        }
        .map_err(gpu)?;
        let mut grads = vec![None; if is_iou { 6 } else { 5 }];
        grads[0] = Some(d_out);
        Ok(grads)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_aux_loss(
    first: &Tensor,
    second: &Tensor,
    asg: &Assignment,
    stats: &Tensor,
    kind: AuxKind,
    weight: f32,
    (fwd_scale_num, bwd_scale_num): (f32, f32),
    (op, zero_name, op_name): (&'static str, &'static str, &'static str),
) -> Result<Tensor> {
    let is_iou = matches!(kind, AuxKind::Iou);
    let device = first.device();
    if second.device() != device {
        return Err(Error::DeviceMismatch { op, lhs: device, rhs: second.device() });
    }
    let ctx = context_for(device).ok_or_else(|| err(format!("{device} is not a folo-gpu device")))?;
    let _ = float_kdt(first.dtype(), op)?;
    let _ = float_kdt(second.dtype(), op)?;
    if stats.device() != device {
        return Err(Error::DeviceMismatch { op, lhs: device, rhs: stats.device() });
    }
    if stats.dtype() != DType::F32 {
        return Err(Error::DTypeMismatch { op, expected: DType::F32, got: stats.dtype() });
    }
    if stats.dims() != [12] {
        return Err(err(format!("{op}: stats shape {:?} must be [12]", stats.dims())));
    }
    check_asg_tensors(device, asg, op, is_iou, false)?;
    let d = &asg.desc;
    let box_shape = [d.b, 4 * d.reg_max, d.a];
    let first_shape = if is_iou { [d.b, 1, d.a] } else { box_shape };
    if first.dims() != first_shape {
        return Err(err(format!("{op}: first input {:?} does not match {first_shape:?}", first.dims())));
    }
    if second.dims() != box_shape {
        return Err(err(format!("{op}: second input {:?} does not match {box_shape:?}", second.dims())));
    }
    if weight == 0.0 || d.slots() == 0 {
        return zero_connected(first, zero_name, op);
    }

    let no_f16 = !ctx.caps().shader_f16;
    let (first_in, second_in) = (prep_f16_in(first, no_f16, false)?, prep_f16_in(second, no_f16, true)?);
    let ((first_t, first_b), (second_t, second_b), (stats_t, stats_b)) =
        (dense(&first_in)?, dense(&second_in)?, dense(stats)?);
    let (pick_b, slot_b) = (
        saved_buf(&asg.picks, "assignment.picks is not dense")?,
        saved_buf(&asg.slots, "assignment.slots is not dense")?,
    );
    let (kdt0, kdt1) = (float_kdt(first_t.dtype(), op)?, float_kdt(second_t.dtype(), op)?);
    let bufs = Buffers { ctx: ctx.clone(), device };
    let (terms, terms_b) = bufs.alloc(DType::F32, &[d.slots()], false)?;
    let (total, total_b) = bufs.alloc(DType::F32, &[], false)?;
    match kind {
        AuxKind::Iou => {
            let meta_b = saved_buf(&asg.meta, "assignment.meta is not dense")?;
            k_aux::iou_forward(&ctx, d, &first_b, &second_b, &meta_b, &pick_b, &slot_b, &terms_b, kdt0, kdt1)
        }
        AuxKind::Golsd { inv_temp } => k_aux::golsd_forward(
            &ctx, d, &first_b, &second_b, &pick_b, &slot_b, &terms_b, kdt0, kdt1, inv_temp,
        ),
    }
    .map_err(gpu)?;
    k_aux::aux_reduce(&ctx, d.slots(), fwd_scale_num, &terms_b, &stats_b, &total_b).map_err(gpu)?;
    drop(terms);

    let saved = Arc::new(AuxSaved {
        ctx,
        device,
        desc: *d,
        kind,
        bwd_scale_num,
        first: first_t,
        second: second_t.clone(),
        meta: is_iou.then(|| asg.meta.clone()),
        picks: asg.picks.clone(),
        slots: asg.slots.clone(),
        stats: stats_t.clone(),
    });
    let mut inputs = vec![&first_in, &second_t];
    if is_iou {
        inputs.push(&asg.meta);
    }
    inputs.extend([&asg.picks, &asg.slots, &stats_t]);
    Tensor::custom_op(op_name, &inputs, total, move |g| saved.backward(g))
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
    check_f32("gain", gain, gain >= 0.0, ">= 0")?;
    let scale_num = ((asg.desc.b as f64) * f64::from(gain)) as f32;
    run_aux_loss(
        iou_raw,
        box_raw,
        asg,
        stats,
        AuxKind::Iou,
        gain,
        (scale_num, scale_num),
        ("folo_gpu::detect::iou_quality_loss", "det_iou_zero_gpu", "det_iou_loss_gpu"),
    )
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
    check_f32("weight", weight, weight >= 0.0, ">= 0")?;
    let temp_ok = temp > 0.0 && temp <= GOLSD_MAX_TEMP && (1.0 / temp).is_finite();
    check_f32("temp", temp, temp_ok, "in (0, 1e6] with finite 1/temp")?;
    let base = (asg.desc.b as f64) * f64::from(weight) * f64::from(temp) / 4.0;
    run_aux_loss(
        early_box_raw,
        final_box_raw,
        asg,
        stats,
        AuxKind::Golsd { inv_temp: 1.0 / temp },
        weight,
        ((base * f64::from(temp)) as f32, base as f32),
        ("folo_gpu::detect::go_lsd_loss", "det_golsd_zero_gpu", "det_golsd_loss_gpu"),
    )
}
