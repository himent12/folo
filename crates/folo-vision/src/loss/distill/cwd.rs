//! Channel-Wise Knowledge Distillation (`CWD`, Shu et al., ICCV 2021) on `[P3, P4, P5]` neck
//! feature maps (`docs/MODEL.md` §8.9).
//!
//! For each pyramid level `l ∈ {P3, P4, P5}` with shape `[B, C_l, H_l, W_l]`, each channel's
//! spatial activation map is normalized into a probability distribution over `H_l × W_l` at
//! temperature `T`:
//! ```text
//! log P_t[b, c, ·] = log_softmax(F_t[b, c, ·] / T, dim = HW),   P_t = exp(log P_t)
//! log P_s[b, c, ·] = log_softmax(F_s[b, c, ·] / T, dim = HW)
//! KL_l             = mean_{b, c} [ Σ_{hw} P_t · (log P_t − log P_s) ] · T²
//! L_cwd            = gain · B · (1/3) · Σ_{l=0..2} KL_l
//! ```
//! Teacher features are detached under `no_grad` so gradients flow strictly into the student
//! features (and any training-only `1×1` projection adapters).

use folo_core::{DType, Error, Result, Tensor, no_grad};

use super::{MAX_GAIN, TEMPERATURE};
use crate::loss::invalid;
use crate::loss::terms::sum_fixed_order;

fn check_dtype(t: &Tensor) -> Result<()> {
    match t.dtype() {
        DType::F32 | DType::F16 => Ok(()),
        other => Err(Error::DTypeMismatch { op: "cwd_loss", expected: DType::F32, got: other }),
    }
}

fn as_f32(t: &Tensor) -> Result<Tensor> {
    match t.dtype() {
        DType::F32 => Ok(t.clone()),
        DType::F16 => t.to_dtype(DType::F32),
        other => Err(Error::DTypeMismatch { op: "cwd_loss", expected: DType::F32, got: other }),
    }
}

fn zero_cwd_loss(s: &[Tensor; 3]) -> Result<Tensor> {
    let dev = s[0].device();
    let out = Tensor::zeros_with([], DType::F32, dev)?;
    let specs = [
        (s[0].shape().clone(), s[0].dtype()),
        (s[1].shape().clone(), s[1].dtype()),
        (s[2].shape().clone(), s[2].dtype()),
    ];
    Tensor::custom_op("cwd_zero", &[&s[0], &s[1], &s[2]], out, move |_| {
        Ok(vec![
            Some(Tensor::zeros_with(&specs[0].0, specs[0].1, dev)?),
            Some(Tensor::zeros_with(&specs[1].0, specs[1].1, dev)?),
            Some(Tensor::zeros_with(&specs[2].0, specs[2].1, dev)?),
        ])
    })
}

/// Channel-Wise Knowledge Distillation loss over `[P3, P4, P5]` neck features.
///
/// - `student_feats`: three `[B, C_l, H_l, W_l]` tensors (projected to match teacher channel widths
///   when needed), differentiable (`F32` or `F16`; computed in `F32`).
/// - `teacher_feats`: three `[B, C_l, H_l, W_l]` tensors (detached internally under `no_grad`).
/// - `temp`: spatial softmax temperature `T ∈ [0.05, 100.0]`.
/// - `gain`: non-negative loss weight `∈ [0.0, MAX_GAIN]`.
///
/// Returns a rank-0 `F32` scalar scaled by `gain * B` to match [`crate::loss::detection_loss`] and
/// [`super::distill_loss`] batch scaling. When `gain == 0.0`, validates inputs and returns a
/// graph-connected zero scalar with exact zero gradients.
pub fn cwd_loss(
    student_feats: &[Tensor; 3],
    teacher_feats: &[Tensor; 3],
    temp: f32,
    gain: f32,
) -> Result<Tensor> {
    if !TEMPERATURE.contains(&temp) {
        return Err(invalid(format!(
            "cwd_loss: temperature must be in {}..={}, got {temp}",
            TEMPERATURE.start(),
            TEMPERATURE.end()
        )));
    }
    if !(0.0..=MAX_GAIN).contains(&gain) {
        return Err(invalid(format!("cwd_loss: gain must be in 0..={MAX_GAIN}, got {gain}")));
    }
    let dev = student_feats[0].device();
    let mut batch: Option<usize> = None;
    let mut dims = [[0usize; 4]; 3];
    for l in 0..3 {
        let (sf, tf) = (&student_feats[l], &teacher_feats[l]);
        if sf.device() != dev || tf.device() != dev {
            return Err(invalid(format!(
                "cwd_loss: level {l} tensors must share device {dev:?} (got {:?} and {:?})",
                sf.device(),
                tf.device()
            )));
        }
        let (sb, sc, sh, sw) = sf.dims4().map_err(|_| {
            invalid(format!("cwd_loss: student_feats[{l}] {:?} must be [B, C, H, W]", sf.dims()))
        })?;
        let t_dims = tf.dims4().map_err(|_| {
            invalid(format!("cwd_loss: teacher_feats[{l}] {:?} must be [B, C, H, W]", tf.dims()))
        })?;
        if (sb, sc, sh, sw) != t_dims {
            return Err(invalid(format!(
                "cwd_loss: level {l} student shape {:?} != teacher shape {:?}",
                sf.dims(),
                tf.dims()
            )));
        }
        if sb == 0 || sc == 0 || sh == 0 || sw == 0 {
            return Err(invalid(format!(
                "cwd_loss: level {l} shape [{sb}, {sc}, {sh}, {sw}] must be non-empty"
            )));
        }
        if let Some(b0) = batch
            && b0 != sb
        {
            return Err(invalid(format!("cwd_loss: level {l} batch {sb} != level 0 batch {b0}")));
        }
        batch = Some(sb);
        dims[l] = [sb, sc, sh, sw];
    }

    for l in 0..3 {
        check_dtype(&student_feats[l])?;
        check_dtype(&teacher_feats[l])?;
    }
    if gain == 0.0 {
        return zero_cwd_loss(student_feats);
    }
    if folo_gpu::distill::supports_cwd(dev, &dims) {
        return folo_gpu::distill::cwd_loss(student_feats, teacher_feats, temp, gain);
    }

    let s_f32 = [as_f32(&student_feats[0])?, as_f32(&student_feats[1])?, as_f32(&student_feats[2])?];
    let b = batch.expect("3 levels");
    let t2 = temp * temp;
    let mut level_sum: Option<Tensor> = None;

    for l in 0..3 {
        let [bl, c, h, w] = dims[l];
        let hw = h * w;
        let sf_flat = s_f32[l].contiguous()?.reshape([bl, c, hw])?;
        let sf_scaled = if temp == 1.0 { sf_flat } else { sf_flat.div_scalar(temp)? };
        let log_ps = sf_scaled.log_softmax(2)?;

        let (pt, log_pt) = {
            let _g = no_grad();
            let tf_flat = as_f32(&teacher_feats[l])?.detach().contiguous()?.reshape([bl, c, hw])?;
            let tf_scaled = if temp == 1.0 { tf_flat } else { tf_flat.div_scalar(temp)? };
            let log_pt = tf_scaled.log_softmax(2)?;
            let pt = log_pt.exp()?;
            (pt, log_pt)
        };

        let kl_bc = pt.mul(&log_pt.sub(&log_ps)?)?.sum(2, false)?;
        let kl_l = sum_fixed_order(&kl_bc)?.mul_scalar(t2 / (bl * c) as f32)?;
        level_sum = Some(match level_sum {
            Some(prev) => prev.add(&kl_l)?,
            None => kl_l,
        });
    }

    level_sum.expect("3 levels").mul_scalar(gain * (b as f32) / 3.0)
}
