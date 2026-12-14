//! F32 BatchNorm / `WsQARepConv3x3` weight materialization, finiteness/dtype staging, and
//! transactional rollback-safe tensor commit helpers for [`super`].

use folo_core::{DType, Device, Tensor, no_grad};
use folo_nn::fuse_conv_bn;
use folo_nn::io::FoloFile;

use super::SrcConvKind;
use crate::error::{OmniError, Result, ensure_omni};

fn load_f32(file: &FoloFile, key: &str) -> Result<Tensor> {
    let t = file.tensor(key)?;
    ensure_omni!(
        t.dtype().is_float(),
        "transfer_from_world_or_vision: expected floating-point tensor for `{key}`, got {}",
        t.dtype()
    );
    Ok(if t.dtype() == DType::F32 { t } else { t.to_dtype(DType::F32)? })
}

pub(super) fn materialize_source_conv(
    file: &FoloFile,
    kind: &SrcConvKind,
    bn_eps: f64,
    label: &str,
) -> Result<(Tensor, Option<Tensor>)> {
    match kind {
        SrcConvKind::Conv { conv_w, conv_b } => {
            let w = load_f32(file, conv_w)?;
            let b = conv_b.as_deref().map(|k| load_f32(file, k)).transpose()?;
            Ok((w, b))
        }
        SrcConvKind::ConvBn { conv_w, conv_b, bn_w, bn_b, bn_rm, bn_rv } => {
            let w = load_f32(file, conv_w)?;
            let cb = conv_b.as_deref().map(|k| load_f32(file, k)).transpose()?;
            fold_with_bn(file, &w, cb.as_ref(), [bn_w, bn_b, bn_rm, bn_rv], bn_eps, label)
        }
        SrcConvKind::WsQARepBn { w3x3, w1x3, w3x1, w1x1, gamma_id, bn_w, bn_b, bn_rm, bn_rv } => {
            let mut w_eff = load_f32(file, w3x3)?;
            w_eff = w_eff.add(&load_f32(file, w1x3)?.pad(&[(1, 1), (0, 0)], 0.0)?)?;
            w_eff = w_eff.add(&load_f32(file, w3x1)?.pad(&[(0, 0), (1, 1)], 0.0)?)?;
            w_eff = w_eff.add(&load_f32(file, w1x1)?.pad(&[(1, 1), (1, 1)], 0.0)?)?;
            if let Some(gk) = gamma_id {
                let g = load_f32(file, gk)?;
                let c = w_eff.dims()[0];
                let id_1x1 = g.reshape([c, 1])?.mul(&Tensor::eye(c))?.reshape([c, c, 1, 1])?;
                w_eff = w_eff.add(&id_1x1.pad(&[(1, 1), (1, 1)], 0.0)?)?;
            }
            fold_with_bn(file, &w_eff, None, [bn_w, bn_b, bn_rm, bn_rv], bn_eps, label)
        }
    }
}

fn fold_with_bn(
    file: &FoloFile,
    w: &Tensor,
    cb: Option<&Tensor>,
    [bn_w, bn_b, bn_rm, bn_rv]: [&str; 4],
    bn_eps: f64,
    label: &str,
) -> Result<(Tensor, Option<Tensor>)> {
    let (gamma, beta, rm, rv) =
        (load_f32(file, bn_w)?, load_f32(file, bn_b)?, load_f32(file, bn_rm)?, load_f32(file, bn_rv)?);
    check_bn_var_positive(&rv, bn_eps, label)?;
    let (wf, bf) = fuse_conv_bn(w, cb, &gamma, &beta, &rm, &rv, bn_eps)?;
    Ok((wf, Some(bf)))
}

fn check_bn_var_positive(rv: &Tensor, bn_eps: f64, label: &str) -> Result<()> {
    let eps = bn_eps as f32;
    for (c, &v) in rv.to_vec::<f32>()?.iter().enumerate() {
        ensure_omni!(
            v.is_finite() && v >= 0.0 && v + eps > 0.0,
            "transfer_from_world_or_vision: `{label}.bn.running_var[{c}]` = {v} yields invalid variance with eps={bn_eps}"
        );
    }
    Ok(())
}

pub(super) fn check_tensor_finite(t_f32: &Tensor, src_label: &str, what: &str) -> Result<()> {
    ensure_omni!(
        t_f32.to_vec::<f32>()?.iter().all(|v| v.is_finite()),
        "transfer_from_world_or_vision: non-finite {what} when folding `{src_label}`"
    );
    Ok(())
}

pub(super) fn prepare_staged_tensor(
    t_f32: Tensor,
    dst_dtype: DType,
    dst_device: Device,
    src_label: &str,
    dst_name: &str,
) -> Result<Tensor> {
    check_tensor_finite(&t_f32, src_label, &format!("value for `{dst_name}`"))?;
    let cast = if dst_dtype == DType::F32 {
        t_f32
    } else {
        let c = t_f32.to_dtype(dst_dtype)?;
        ensure_omni!(
            c.to_dtype(DType::F32)?.to_vec::<f32>()?.iter().all(|v| v.is_finite()),
            "transfer_from_world_or_vision: value overflowed {dst_dtype} when staging `{src_label}` into `{dst_name}`"
        );
        c
    };
    Ok(if cast.device() == dst_device { cast } else { cast.to_device(dst_device)? })
}

/// Preflight every destination tensor for writability, snapshot originals, and transactionally
/// copy all staged tensors into their destinations (rolling back every earlier write on error).
pub(in crate::train) fn commit_staged_tensors(plan: Vec<(String, Tensor, Tensor)>) -> Result<Vec<String>> {
    commit_staged_tensors_with(plan, |dst, src| dst.copy_from(src))
}

fn commit_staged_tensors_with<F>(plan: Vec<(String, Tensor, Tensor)>, mut write_fn: F) -> Result<Vec<String>>
where
    F: FnMut(&Tensor, &Tensor) -> folo_core::Result<()>,
{
    let _ng = no_grad();
    for (name, dst, src) in &plan {
        ensure_omni!(
            dst.layout().is_non_overlapping(),
            "transfer_from_world_or_vision: target tensor `{name}` is a broadcast/overlapping view and cannot be written"
        );
        ensure_omni!(
            dst.dims() == src.dims(),
            "transfer_from_world_or_vision: staged shape {:?} != target `{name}` shape {:?}",
            src.dims(),
            dst.dims()
        );
        ensure_omni!(
            dst.dtype() == src.dtype() && dst.device() == src.device(),
            "transfer_from_world_or_vision: staged ({}, {:?}) != target `{name}` ({}, {:?})",
            src.dtype(),
            src.device(),
            dst.dtype(),
            dst.device()
        );
    }

    let mut backups = Vec::with_capacity(plan.len());
    for (_, dst, _) in &plan {
        let backup = Tensor::zeros_with(dst.shape().clone(), dst.dtype(), dst.device())?;
        backup.copy_from(dst)?;
        backups.push(backup);
    }

    let mut applied: Vec<(String, Tensor, Tensor)> = Vec::with_capacity(plan.len());
    let mut loaded_names = Vec::with_capacity(plan.len());
    for ((name, dst, src), backup) in plan.into_iter().zip(backups) {
        if let Err(err) = write_fn(&dst, &src) {
            let mut rollback_errs = Vec::new();
            if let Err(rb_err) = dst.copy_from(&backup) {
                rollback_errs.push(format!("{name}: {rb_err}"));
            }
            for (prev_name, prev_dst, prev_backup) in applied.into_iter().rev() {
                if let Err(rb_err) = prev_dst.copy_from(&prev_backup) {
                    rollback_errs.push(format!("{prev_name}: {rb_err}"));
                }
            }
            if !rollback_errs.is_empty() {
                return Err(OmniError::Invalid(format!(
                    "transfer_from_world_or_vision: commit failed on `{name}` ({err}); rollback failed: {}",
                    rollback_errs.join("; ")
                )));
            }
            return Err(err.into());
        }
        applied.push((name.clone(), dst, backup));
        loaded_names.push(name);
    }
    Ok(loaded_names)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commit_staged_tensors_rolls_back_earlier_writes_on_late_copy_error() {
        let d0 = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], [2, 2]).unwrap();
        let d1 = Tensor::from_vec(vec![5.0f32, 6.0, 7.0, 8.0], [2, 2]).unwrap();
        let d2 = Tensor::from_vec(vec![9.0f32, 10.0, 11.0, 12.0], [2, 2]).unwrap();
        let s0 = Tensor::from_vec(vec![101.0f32, 102.0, 103.0, 104.0], [2, 2]).unwrap();
        let s1 = Tensor::from_vec(vec![201.0f32, 202.0, 203.0, 204.0], [2, 2]).unwrap();
        let s2 = Tensor::from_vec(vec![301.0f32, 302.0, 303.0, 304.0], [2, 2]).unwrap();

        let plan = vec![
            ("t0".to_string(), d0.clone(), s0),
            ("t1".to_string(), d1.clone(), s1),
            ("t2".to_string(), d2.clone(), s2),
        ];
        let mut calls = 0usize;
        let err = commit_staged_tensors_with(plan, |dst, src| {
            calls += 1;
            if calls == 3 {
                dst.copy_from(src)?;
                return Err(folo_core::Error::Backend {
                    backend: "test",
                    msg: "simulated backend copy failure".into(),
                });
            }
            dst.copy_from(src)
        })
        .unwrap_err();
        assert!(err.to_string().contains("simulated backend copy failure"));
        assert_eq!(d0.to_vec::<f32>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(d1.to_vec::<f32>().unwrap(), vec![5.0, 6.0, 7.0, 8.0]);
        assert_eq!(d2.to_vec::<f32>().unwrap(), vec![9.0, 10.0, 11.0, 12.0]);
    }
}
