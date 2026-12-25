//! Zero-adapter Box + Cls CrossKD loss (`docs/MODEL.md` §11.1): passes the student's intermediate
//! head features (`box.conv0`, `cls.align`) through the frozen teacher's head tail
//! (`box.conv1 -> box.out`, `cls.conv0 -> cls.out`) and distills those cross-head logits against
//! the teacher's own predictions using the exact same KL/DFL/BCKD/GT-verify formulation as
//! [`super::distill_loss`] (both CPU and fused GPU).

use folo_core::{DType, Error, Result, Tensor};

use super::{
    DistillConfig, DistillLoss, DistillTargets, MAX_GAIN, distill_loss_fused_device,
    distill_loss_fused_with_context, distill_loss_with_context,
};
use crate::loss::invalid;

fn as_f32_student(t: &Tensor) -> Result<Tensor> {
    match t.dtype() {
        DType::F32 => Ok(t.clone()),
        DType::F16 => t.to_dtype(DType::F32),
        other => Err(Error::DTypeMismatch { op: "cross_kd_loss", expected: DType::F32, got: other }),
    }
}

fn zero_cross_loss(box_f32: &Tensor, cls_f32: &Tensor) -> Result<DistillLoss> {
    let dev = box_f32.device();
    if cls_f32.device() != dev {
        return Err(invalid("cross_kd_loss: student_cross_box and student_cross_cls must share a device"));
    }
    let out = Tensor::zeros_with([], DType::F32, dev)?;
    let (bs, cs) = (box_f32.shape().clone(), cls_f32.shape().clone());
    let total = Tensor::custom_op("cross_kd_zero", &[box_f32, cls_f32], out, move |_| {
        Ok(vec![
            Some(Tensor::zeros_with(&bs, DType::F32, dev)?),
            Some(Tensor::zeros_with(&cs, DType::F32, dev)?),
        ])
    })?;
    Ok(DistillLoss { total, cls: 0.0, dfl: 0.0 })
}

fn run_cross_kd(
    op: &str,
    (student_box, student_cls): (&Tensor, &Tensor),
    (ref_box, ref_cls): (&Tensor, &Tensor),
    cfg: &DistillConfig,
    check_zero: impl FnOnce(usize, usize, usize, usize) -> bool,
    run: impl FnOnce(&Tensor, &Tensor, &DistillConfig) -> Result<DistillLoss>,
) -> Result<DistillLoss> {
    if !(0.0..=MAX_GAIN).contains(&cfg.cross_kd_gain) {
        return Err(invalid(format!(
            "cross_kd_loss: cross_kd_gain must be in 0..={MAX_GAIN}, got {}",
            cfg.cross_kd_gain
        )));
    }
    let (bx, cx) = (as_f32_student(student_box)?, as_f32_student(student_cls)?);
    if cfg.cross_kd_gain == 0.0 {
        let ((b, nc, a), (b2, ch, a2)) = (cx.dims3()?, bx.dims3()?);
        if (b2, a2) != (b, a) || ch == 0 || !ch.is_multiple_of(4) || !check_zero(b, nc, ch, a) {
            return Err(invalid(format!(
                "{op}: student box {} / cls {} do not match teacher/targets {} / {}",
                bx.shape(),
                cx.shape(),
                ref_box.shape(),
                ref_cls.shape()
            )));
        }
        return zero_cross_loss(&bx, &cx);
    }
    let eff = DistillConfig {
        cls_gain: cfg.cls_gain * cfg.cross_kd_gain,
        dfl_gain: cfg.dfl_gain * cfg.cross_kd_gain,
        ..cfg.clone()
    };
    run(&bx, &cx, &eff)
}

/// Zero-adapter CrossKD distillation loss for student cross-head raw outputs
/// (`student_cross_box: [B, 4·reg_max, A]`, `student_cross_cls: [B, nc, A]`) against teacher targets,
/// scaled by `cfg.cross_kd_gain`.
pub fn cross_kd_loss(
    student_cross_box: &Tensor,
    student_cross_cls: &Tensor,
    targets: &DistillTargets,
    target_score_sum: f32,
    cfg: &DistillConfig,
) -> Result<DistillLoss> {
    cross_kd_loss_with_context(
        student_cross_box,
        student_cross_cls,
        targets,
        target_score_sum,
        cfg,
        None,
        None,
    )
}

/// [`cross_kd_loss`] with optional supervised assignment context (`gt_asg` for BCKD positive target
/// clamping and `anchor_ver_w` for GT-verified DFL KD).
pub fn cross_kd_loss_with_context(
    student_cross_box: &Tensor,
    student_cross_cls: &Tensor,
    targets: &DistillTargets,
    target_score_sum: f32,
    cfg: &DistillConfig,
    gt_asg: Option<&crate::loss::BatchAssignment>,
    anchor_ver_w: Option<&Tensor>,
) -> Result<DistillLoss> {
    run_cross_kd(
        "cross_kd_loss",
        (student_cross_box, student_cross_cls),
        (&targets.box_weight, &targets.cls_prob),
        cfg,
        |b, nc, ch, a| {
            targets.cls_prob.dims() == [b, nc, a] && targets.box_weight.dims() == [b, 4, ch / 4, a]
        },
        |bx, cx, eff| distill_loss_with_context(bx, cx, targets, target_score_sum, eff, gt_asg, anchor_ver_w),
    )
}

/// Fused GPU CrossKD distillation loss reusing [`super::distill_loss_fused`], scaled by
/// `cfg.cross_kd_gain`.
pub fn cross_kd_loss_fused(
    student_cross_box: &Tensor,
    student_cross_cls: &Tensor,
    teacher_box: &Tensor,
    teacher_cls: &Tensor,
    target_score_sum: f32,
    cfg: &DistillConfig,
) -> Result<DistillLoss> {
    cross_kd_loss_fused_with_context(
        student_cross_box,
        student_cross_cls,
        teacher_box,
        teacher_cls,
        target_score_sum,
        cfg,
        None,
    )
}

/// [`cross_kd_loss_fused`] with optional GPU supervised assignment context for conflict-free BCKD and
/// GT-verified DFL KD.
pub fn cross_kd_loss_fused_with_context(
    student_cross_box: &Tensor,
    student_cross_cls: &Tensor,
    teacher_box: &Tensor,
    teacher_cls: &Tensor,
    target_score_sum: f32,
    cfg: &DistillConfig,
    gt_asg: Option<&folo_gpu::detect::Assignment>,
) -> Result<DistillLoss> {
    run_cross_kd(
        "cross_kd_loss_fused",
        (student_cross_box, student_cross_cls),
        (teacher_box, teacher_cls),
        cfg,
        |b, nc, ch, a| teacher_box.dims() == [b, ch, a] && teacher_cls.dims() == [b, nc, a],
        |bx, cx, eff| {
            distill_loss_fused_with_context(bx, cx, teacher_box, teacher_cls, target_score_sum, eff, gt_asg)
        },
    )
}

/// Zero-sync device-normalised variant of [`cross_kd_loss_fused_with_context`], scaling `total` on
/// device by `inv_normaliser` and returning `(scaled_total, raw_stats)`.
pub fn cross_kd_loss_fused_device(
    student_cross_box: &Tensor,
    student_cross_cls: &Tensor,
    teacher_box: &Tensor,
    teacher_cls: &Tensor,
    inv_normaliser: &Tensor,
    cfg: &DistillConfig,
    gt_asg: Option<&folo_gpu::detect::Assignment>,
) -> Result<(Tensor, Tensor)> {
    const OP: &str = "cross_kd_loss_fused_device";
    if !(0.0..=MAX_GAIN).contains(&cfg.cross_kd_gain) {
        return Err(invalid(format!(
            "cross_kd_loss: cross_kd_gain must be in 0..={MAX_GAIN}, got {}",
            cfg.cross_kd_gain
        )));
    }
    let (bx, cx) = (as_f32_student(student_cross_box)?, as_f32_student(student_cross_cls)?);
    if cfg.cross_kd_gain == 0.0 {
        let dev = bx.device();
        if inv_normaliser.device() != dev {
            return Err(Error::DeviceMismatch { op: OP, lhs: dev, rhs: inv_normaliser.device() });
        }
        if inv_normaliser.dtype() != DType::F32 {
            return Err(Error::DTypeMismatch { op: OP, expected: DType::F32, got: inv_normaliser.dtype() });
        }
        if !inv_normaliser.dims().is_empty() {
            return Err(invalid(format!(
                "{OP}: inv_normaliser {:?} must be a rank-0 scalar",
                inv_normaliser.dims()
            )));
        }
        let ((b, nc, a), (b2, ch, a2)) = (cx.dims3()?, bx.dims3()?);
        if (b2, a2) != (b, a)
            || ch == 0
            || !ch.is_multiple_of(4)
            || teacher_box.dims() != [b, ch, a]
            || teacher_cls.dims() != [b, nc, a]
        {
            return Err(invalid(format!(
                "{OP}: student box {} / cls {} do not match teacher {} / {}",
                bx.shape(),
                cx.shape(),
                teacher_box.shape(),
                teacher_cls.shape()
            )));
        }
        return Ok((zero_cross_loss(&bx, &cx)?.total, Tensor::zeros_with([4], DType::F32, dev)?));
    }
    let eff = DistillConfig {
        cls_gain: cfg.cls_gain * cfg.cross_kd_gain,
        dfl_gain: cfg.dfl_gain * cfg.cross_kd_gain,
        ..cfg.clone()
    };
    distill_loss_fused_device(&bx, &cx, teacher_box, teacher_cls, inv_normaliser, &eff, gt_asg)
}
