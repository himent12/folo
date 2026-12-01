//! Fused class + DFL KL distillation term (docs/MODEL.md §8.9) on folo-core GPU tensors.

use std::sync::Arc;

use folo_core::{DType, Device, Error, Result, Tensor};

use crate::backend::{context_for, dense_buffer};
use crate::context::GpuContext;
use crate::detect::{Buffers, dense, gpu, prep_upstream_grad};
use crate::kernels::distill::{self as k, KdDesc};

/// Settings for [`distill_loss`] and [`distill_loss_with_context`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KdSettings {
    /// DFL bins per side.
    pub reg_max: usize,
    /// Class term weight `λc`.
    pub cls_gain: f32,
    /// DFL term weight `λd`.
    pub dfl_gain: f32,
    /// DFL temperature `T > 0`.
    pub temperature: f32,
    /// Supervised normaliser `N >= 1`.
    pub normaliser: f32,
    /// BCKD focal disagreement exponent (`0.0` = plain Bernoulli KL).
    pub bckd_gamma: f32,
}

/// Output of [`distill_loss`].
pub struct DeviceKd {
    /// `B · (λc · L_kc + λd · L_kd)`, rank 0, differentiable w.r.t. student `box_raw` and `cls_raw`.
    pub total: Tensor,
    /// `[4]` f32: `λc · L_kc`, `λd · L_kd`, non-finite flag (`1` or `0`), `0`.
    pub stats: Tensor,
}

fn err(msg: impl Into<String>) -> Error {
    Error::InvalidArgument { op: "folo_gpu::distill", msg: msg.into() }
}

fn check(student: [&Tensor; 2], teacher: [&Tensor; 2], s: &KdSettings) -> Result<KdDesc> {
    let ([s_box, s_cls], [t_box, t_cls]) = (student, teacher);
    for t in student {
        if t.dtype() != DType::F32 {
            return Err(Error::DTypeMismatch {
                op: "folo_gpu::distill",
                expected: DType::F32,
                got: t.dtype(),
            });
        }
    }
    let tf = t_cls.dtype();
    if !matches!(tf, DType::F32 | DType::F16) || t_box.dtype() != tf {
        return Err(err(format!("teacher outputs must both be f32 or f16, got {} and {tf}", t_box.dtype())));
    }
    let device = s_cls.device();
    for t in [s_box, t_box, t_cls] {
        if t.device() != device {
            return Err(Error::DeviceMismatch { op: "folo_gpu::distill", lhs: device, rhs: t.device() });
        }
    }
    let ((b, ch, a), (b2, nc, a2)) = match (s_box.dims3(), s_cls.dims3()) {
        (Ok(x), Ok(y)) => (x, y),
        _ => return Err(err("box_raw and cls_raw must be rank 3")),
    };
    if s.reg_max.checked_mul(4) != Some(ch)
        || (b2, a2) != (b, a)
        || t_box.dims() != s_box.dims()
        || t_cls.dims() != s_cls.dims()
    {
        return Err(err(format!(
            "student {:?} / {:?} and teacher {:?} / {:?} must be [B, {}, A] and [B, nc, A]",
            s_box.dims(),
            s_cls.dims(),
            t_box.dims(),
            t_cls.dims(),
            s.reg_max.saturating_mul(4)
        )));
    }
    if !(s.temperature.is_finite() && s.temperature > 0.0 && s.normaliser >= 1.0) {
        return Err(err(format!("temperature {} must be > 0 and N {} >= 1", s.temperature, s.normaliser)));
    }
    if !(s.bckd_gamma.is_finite() && s.bckd_gamma >= 0.0) {
        return Err(err(format!("bckd_gamma {} must be finite and >= 0", s.bckd_gamma)));
    }
    let d = KdDesc { b, a, nc, reg_max: s.reg_max, teacher_f16: tf == DType::F16, bckd_gamma: s.bckd_gamma };
    d.validate().map_err(|e| err(e.to_string()))?;
    Ok(d)
}

/// Whether [`distill_loss`] supports a student head of `(b, nc, a, reg_max)`.
pub fn supports(b: usize, nc: usize, a: usize, reg_max: usize) -> bool {
    KdDesc { b, a, nc, reg_max, teacher_f16: false, bckd_gamma: 0.0 }.validate().is_ok()
}

struct Saved {
    ctx: GpuContext,
    device: Device,
    desc: KdDesc,
    inputs: [Tensor; 4],
    gt_dense: Option<Tensor>,
    ver_w: Option<Tensor>,
    temp: f32,
    scales: [f32; 2],
}

impl Saved {
    fn backward(&self, g: &Tensor) -> Result<Vec<Option<Tensor>>> {
        let d = &self.desc;
        let (_g, gbuf) = prep_upstream_grad(g, self.device, "folo_gpu::distill")?;
        let buf = |t: &Tensor| dense_buffer(t).ok_or_else(|| err("saved tensor is not dense"));
        let [s_box, s_cls, t_box, t_cls] = &self.inputs;
        let bufs = Buffers { ctx: self.ctx.clone(), device: self.device };
        let (dbox, dbox_b) = bufs.alloc(DType::F32, &[d.b, 4 * d.reg_max, d.a], false)?;
        let (dcls, dcls_b) = bufs.alloc(DType::F32, &[d.b, d.nc, d.a], false)?;
        let gt_b = self.gt_dense.as_ref().map(&buf).transpose()?;
        let vw_b = self.ver_w.as_ref().map(&buf).transpose()?;
        k::backward(
            &self.ctx,
            d,
            [&buf(s_box)?, &buf(s_cls)?],
            [&buf(t_box)?, &buf(t_cls)?],
            gt_b.as_ref(),
            vw_b.as_ref(),
            self.temp,
            self.scales,
            &gbuf,
            &dbox_b,
            &dcls_b,
        )
        .map_err(gpu)?;
        let mut grads = vec![Some(dbox), Some(dcls), None, None];
        if self.gt_dense.is_some() {
            grads.push(None);
        }
        Ok(grads)
    }
}

fn backward_scales(s: &KdSettings, b: usize) -> [f32; 2] {
    let (n, t, b) = (f64::from(s.normaliser), f64::from(s.temperature), b as f64);
    [(b * f64::from(s.cls_gain) / n) as f32, (b * f64::from(s.dfl_gain) * t / (4.0 * n)) as f32]
}

/// Fused class + DFL distillation loss on a folo-gpu device.
pub fn distill_loss(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    teacher_box: &Tensor,
    teacher_cls: &Tensor,
    s: &KdSettings,
) -> Result<DeviceKd> {
    distill_loss_with_context(box_raw, cls_raw, teacher_box, teacher_cls, s, None, false)
}

/// [`distill_loss`] with optional supervised [`crate::detect::Assignment`] context for BCKD / GT-verified DFL KD.
pub fn distill_loss_with_context(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    teacher_box: &Tensor,
    teacher_cls: &Tensor,
    s: &KdSettings,
    gt_asg: Option<&crate::detect::Assignment>,
    gt_verify: bool,
) -> Result<DeviceKd> {
    let d = check([box_raw, cls_raw], [teacher_box, teacher_cls], s)?;
    let device = box_raw.device();
    let ctx = context_for(device).ok_or_else(|| err(format!("{device} is not a folo-gpu device")))?;
    let bufs = Buffers { ctx: ctx.clone(), device };
    let ((sb, sb_b), (sc, sc_b)) = (dense(box_raw)?, dense(cls_raw)?);
    let ((tb, tb_b), (tc, tc_b)) = (dense(teacher_box)?, dense(teacher_cls)?);
    if let Some(asg) = gt_asg {
        let ad = &asg.desc;
        if (ad.b, ad.a, ad.nc, ad.reg_max) != (d.b, d.a, d.nc, d.reg_max) {
            return Err(err(format!(
                "assignment (B={}, A={}, nc={}, reg_max={}) does not match distillation head ({}, {}, {}, {})",
                ad.b, ad.a, ad.nc, ad.reg_max, d.b, d.a, d.nc, d.reg_max
            )));
        }
        ad.validate().map_err(gpu)?;
        for (name, t, want) in [
            ("dense", &asg.dense, vec![2, d.b, d.a]),
            ("meta", &asg.meta, vec![ad.meta_words()]),
            ("picks", &asg.picks, vec![d.b, ad.g, ad.k, 3]),
            ("slots", &asg.slots, vec![d.b, ad.g, ad.k, 2]),
        ] {
            if t.device() != device {
                return Err(Error::DeviceMismatch { op: "folo_gpu::distill", lhs: device, rhs: t.device() });
            }
            if t.dtype() != DType::U32 {
                return Err(Error::DTypeMismatch {
                    op: "folo_gpu::distill",
                    expected: DType::U32,
                    got: t.dtype(),
                });
            }
            if t.dims() != want.as_slice() {
                return Err(err(format!(
                    "assignment.{name} shape {:?} does not match expected {want:?}",
                    t.dims()
                )));
            }
        }
    }
    let gpu_buf =
        |t: &Tensor, name| dense_buffer(t).ok_or_else(|| err(format!("assignment {name} is not on GPU")));
    let (gt_dense_t, gt_dense_b) = match gt_asg.filter(|_| s.bckd_gamma > 0.0) {
        Some(asg) => (Some(asg.dense.clone()), Some(gpu_buf(&asg.dense, "dense")?)),
        None => (None, None),
    };
    let (ver_w_t, ver_w_b) = match gt_asg.filter(|_| gt_verify) {
        Some(asg) => {
            let (vw_t, vw_b) = bufs.alloc(DType::F32, &[d.b, d.a], true)?;
            k::gt_verify_weights(
                &ctx,
                &asg.desc,
                d.teacher_f16,
                &sb_b,
                &tb_b,
                &gpu_buf(&asg.meta, "meta")?,
                &gpu_buf(&asg.picks, "picks")?,
                &gpu_buf(&asg.slots, "slots")?,
                &vw_b,
            )
            .map_err(gpu)?;
            (Some(vw_t), Some(vw_b))
        }
        None if gt_verify => return Err(err("gt_verify requires a matching device Assignment")),
        None => (None, None),
    };
    let (_pc, pc) = bufs.alloc(DType::F32, &[d.cls_partials()], false)?;
    let (_pd, pd) = bufs.alloc(DType::F32, &[d.dfl_partials(&ctx).map_err(gpu)?], false)?;
    let (_misc, misc) = bufs.alloc(DType::U32, &[4], true)?;
    let (stats, stats_b) = bufs.alloc(DType::F32, &[4], false)?;
    let (total, total_b) = bufs.alloc(DType::F32, &[], false)?;
    let (n, t, nb) = (s.normaliser, s.temperature, d.b as f32);
    k::forward(
        &ctx,
        &d,
        [&sb_b, &sc_b],
        [&tb_b, &tc_b],
        gt_dense_b.as_ref(),
        ver_w_b.as_ref(),
        t,
        [s.cls_gain / n, s.dfl_gain * t * t / (4.0 * n), nb],
        &pc,
        &pd,
        &misc,
        &stats_b,
        &total_b,
    )
    .map_err(gpu)?;
    let gt_input = gt_dense_t.clone();
    let saved = Arc::new(Saved {
        ctx: ctx.clone(),
        device,
        desc: d,
        inputs: [sb, sc, tb, tc],
        gt_dense: gt_dense_t,
        ver_w: ver_w_t,
        temp: t,
        scales: backward_scales(s, d.b),
    });
    let mut inputs = vec![box_raw, cls_raw, teacher_box, teacher_cls];
    if let Some(gt) = gt_input.as_ref() {
        inputs.push(gt);
    }
    let total = Tensor::custom_op("distill_loss_gpu", &inputs, total, move |g| saved.backward(g))?;
    Ok(DeviceKd { total, stats })
}
