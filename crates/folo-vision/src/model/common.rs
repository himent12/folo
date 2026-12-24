//! Shared runtime helpers for [`super::FoloModel`] and [`super::v2::FoloV2Model`]: named tensor
//! copying, eval-clone finalisation, and int8 plan validation/lookup.

use std::sync::Arc;

use folo_core::{DType, Device, Tensor};
use folo_nn::{Error, Module, Result};

use super::quant;

pub(crate) fn copy_named_tensors(
    src: &dyn Module,
    dst: &dyn Module,
    ctx: &str,
    to_cpu_f32: bool,
) -> Result<()> {
    let _g = folo_core::no_grad();
    let src_ts = src.named_tensors();
    let dst_ts = dst.named_tensors();
    if src_ts.len() != dst_ts.len() {
        return Err(Error::Invalid(format!(
            "{ctx}: tensor count mismatch ({} vs {})",
            src_ts.len(),
            dst_ts.len()
        )));
    }
    for (s, d) in src_ts.iter().zip(&dst_ts) {
        if s.name != d.name {
            return Err(Error::Invalid(format!(
                "{ctx}: tensor name mismatch (`{}` vs `{}`)",
                s.name, d.name
            )));
        }
        if to_cpu_f32 {
            let cpu = if s.tensor.device().is_cpu() {
                s.tensor.clone()
            } else {
                s.tensor.to_device(Device::Cpu)?
            };
            let f32_t = if cpu.dtype() == DType::F32 { cpu } else { cpu.to_dtype(DType::F32)? };
            d.tensor.copy_from(&f32_t)?;
        } else if d.tensor.device() != s.tensor.device() {
            d.tensor.copy_from(&s.tensor.to_device(d.tensor.device())?)?;
        } else {
            d.tensor.copy_from(&s.tensor)?;
        }
    }
    Ok(())
}

pub(crate) fn clone_active_int8(
    dst: &dyn Module,
    active: Option<&Arc<quant::Int8Plan>>,
) -> Option<Arc<quant::Int8Plan>> {
    active.map(|p| Arc::new(quant::Int8Plan::new_for_module(p.calibration().clone(), dst)))
}

pub(crate) fn finalize_eval_clone(m: &dyn Module) {
    m.eval();
    for p in m.parameters() {
        p.set_requires_grad(false);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_set_int8(
    module: &dyn Module,
    fused: bool,
    dtype: DType,
    dev: Device,
    in_ch: usize,
    cal: Option<quant::Calibration>,
    fuse_hint: &str,
    fp_err: &str,
    check_fake: impl FnOnce(&quant::Calibration, &Tensor) -> Result<()>,
) -> Result<Option<Arc<quant::Int8Plan>>> {
    if cal.is_some() && (!fused || dtype != DType::F32) {
        return Err(Error::Invalid(format!("int8 needs a fused F32 model ({fuse_hint})")));
    }
    if cal.is_some() && !dev.is_cpu() {
        return Err(Error::Invalid("int8 runs on the CPU: move the model there first".into()));
    }
    if let Some(want) = cal.as_ref().and_then(|c| c.weights.as_deref())
        && want != quant::fingerprint_module(module)?
    {
        return Err(Error::Invalid(fp_err.into()));
    }
    if let Some(c) = &cal {
        let x = Tensor::zeros([1, in_ch, 64, 64]);
        let _g = folo_core::no_grad();
        check_fake(c, &x).map_err(|e| Error::Invalid(e.to_string()))?;
    }
    Ok(cal.map(|c| Arc::new(quant::Int8Plan::new_for_module(c, module))))
}

pub(crate) fn active_int8_plan<'a>(
    module: &dyn Module,
    dtype: DType,
    int8: &'a Option<Arc<quant::Int8Plan>>,
) -> Option<&'a Arc<quant::Int8Plan>> {
    (dtype == DType::F32)
        .then(|| int8.as_ref().filter(|p| p.check_module(module, || quant::fingerprint_module(module))))
        .flatten()
}

#[inline]
pub(crate) fn has_u8_stem(
    dev: Device,
    training: bool,
    in_ch: usize,
    dtype: DType,
    int8: &Option<Arc<quant::Int8Plan>>,
    stem_name: &str,
) -> bool {
    dev.is_cpu()
        && !training
        && in_ch == 3
        && dtype == DType::F32
        && int8.as_ref().is_some_and(|p| {
            !p.is_invalidated() && p.calibration().u8_stem && !p.calibration().is_f32(stem_name)
        })
}

pub(crate) fn u8_stem_plan(
    module: &dyn Module,
    dev: Device,
    training: bool,
    in_ch: usize,
    dtype: DType,
    int8: &Option<Arc<quant::Int8Plan>>,
    stem_name: &str,
) -> Option<Arc<quant::Int8Plan>> {
    (dev.is_cpu() && !training && in_ch == 3)
        .then(|| {
            active_int8_plan(module, dtype, int8)
                .filter(|p| p.calibration().u8_stem && !p.calibration().is_f32(stem_name))
                .cloned()
        })
        .flatten()
}
