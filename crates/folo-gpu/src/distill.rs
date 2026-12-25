//! Fused class + DFL KL distillation term (docs/MODEL.md §8.9) on folo-core GPU tensors.

use std::sync::Arc;

use folo_core::{DType, Device, Error, Result, Tensor, no_grad};

use crate::backend::{context_for, dense_buffer};
use crate::context::GpuContext;
use crate::detect::{Buffers, dense, gpu, prep_upstream_grad};
use crate::kernels::distill::{self as k, KdDesc};
use crate::kernels::distill_feat as k_feat;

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
        let gt_b = self.gt_dense.as_ref().map(buf).transpose()?;
        let vw_b = self.ver_w.as_ref().map(buf).transpose()?;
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

// ---------------------------------------------------------------------------
// Fused CWD & Masked VFM Cosine Feature Distillation (docs/MODEL.md §8.9)
// ---------------------------------------------------------------------------

fn kernel_dtype(dt: DType, op: &'static str) -> Result<crate::DType> {
    match dt {
        DType::F32 => Ok(crate::DType::F32),
        DType::F16 => Ok(crate::DType::F16),
        other => Err(Error::DTypeMismatch { op, expected: DType::F32, got: other }),
    }
}

fn cwd_dims_fit(dims: &[[usize; 4]; 3]) -> bool {
    dims.iter().all(|&[b, c, h, w]| {
        b.checked_mul(c)
            .and_then(|bc| bc.checked_mul(h))
            .and_then(|x| x.checked_mul(w))
            .is_some_and(|n| n <= u32::MAX as usize)
    })
}

fn vfm_dims_fit([b, c, h, w]: [usize; 4]) -> bool {
    b.checked_mul(c)
        .and_then(|bc| bc.checked_add(1))
        .and_then(|x| x.checked_mul(h))
        .and_then(|x| x.checked_mul(w))
        .is_some_and(|n| n <= u32::MAX as usize)
}

/// Whether [`cwd_loss`] can run on `device` for three `[B, C_l, H_l, W_l]` pyramid levels.
pub fn supports_cwd(device: Device, dims: &[[usize; 4]; 3]) -> bool {
    context_for(device).is_some_and(|ctx| ctx.caps().max_storage_buffers >= 4) && cwd_dims_fit(dims)
}

/// Whether [`vfm_cosine_loss`] can run on `device` for shape `[B, C, H, W]`.
pub fn supports_vfm(device: Device, dims: [usize; 4]) -> bool {
    context_for(device).is_some_and(|ctx| ctx.caps().max_storage_buffers >= 6) && vfm_dims_fit(dims)
}

struct CwdSaved {
    ctx: GpuContext,
    device: Device,
    dims: [[usize; 4]; 3],
    temp: f32,
    gain: f32,
    saved: [Option<(Tensor, Tensor)>; 3],
}

impl CwdSaved {
    fn backward(&self, g: &Tensor) -> Result<Vec<Option<Tensor>>> {
        let (_g, gbuf) = prep_upstream_grad(g, self.device, "folo_gpu::distill::cwd_loss")?;
        let bufs = Buffers { ctx: self.ctx.clone(), device: self.device };
        let mut grads = Vec::with_capacity(6);
        let mut teacher_count = 0usize;
        for l in 0..3 {
            let Some((s, t)) = &self.saved[l] else {
                grads.push(None);
                continue;
            };
            teacher_count += 1;
            let [b, c, h, w] = self.dims[l];
            let s_dt = s.dtype();
            let s_kdt = kernel_dtype(s_dt, "folo_gpu::distill::cwd_loss")?;
            let t_kdt = kernel_dtype(t.dtype(), "folo_gpu::distill::cwd_loss")?;
            let sb = dense_buffer(s).ok_or_else(|| err("saved CWD student tensor is not dense"))?;
            let tb = dense_buffer(t).ok_or_else(|| err("saved CWD teacher tensor is not dense"))?;
            let (ds, ds_b) = bufs.alloc(s_dt, &[b, c, h, w], false)?;
            let scale_l = (f64::from(self.gain) * f64::from(self.temp) / (3.0 * c as f64)) as f32;
            k_feat::cwd_backward_level(
                &self.ctx,
                &sb,
                &tb,
                &gbuf,
                &ds_b,
                [b, c, h, w],
                s_kdt,
                t_kdt,
                self.temp,
                scale_l,
            )
            .map_err(gpu)?;
            grads.push(Some(ds));
        }
        grads.resize_with(3 + teacher_count, || None);
        Ok(grads)
    }
}

/// Fused GPU Channel-Wise Knowledge Distillation loss over `[P3, P4, P5]` neck features (`docs/MODEL.md` §8.9).
///
/// Saves only the original student/teacher tensors (in their native `F16` or `F32` dtype) on the autograd
/// tape with zero `[B, C, H, W]` intermediates and zero host readbacks.
pub fn cwd_loss(
    student_feats: &[Tensor; 3],
    teacher_feats: &[Tensor; 3],
    temp: f32,
    gain: f32,
) -> Result<Tensor> {
    const OP: &str = "folo_gpu::distill::cwd_loss";
    if !(temp.is_finite() && temp > 0.0) {
        return Err(err(format!("cwd_loss: temperature must be finite and > 0, got {temp}")));
    }
    if !(gain.is_finite() && gain >= 0.0) {
        return Err(err(format!("cwd_loss: gain must be finite and >= 0, got {gain}")));
    }
    let dev = student_feats[0].device();
    let ctx = context_for(dev).ok_or_else(|| err(format!("{dev} is not a folo-gpu device")))?;
    let mut dims = [[0usize; 4]; 3];
    for l in 0..3 {
        let (sf, tf) = (&student_feats[l], &teacher_feats[l]);
        if sf.device() != dev || tf.device() != dev {
            return Err(Error::DeviceMismatch {
                op: OP,
                lhs: dev,
                rhs: if sf.device() != dev { sf.device() } else { tf.device() },
            });
        }
        let _ = kernel_dtype(sf.dtype(), OP)?;
        let _ = kernel_dtype(tf.dtype(), OP)?;
        let (sb, sc, sh, sw) = sf
            .dims4()
            .map_err(|_| err(format!("cwd_loss: student_feats[{l}] {:?} must be [B, C, H, W]", sf.dims())))?;
        let td = tf
            .dims4()
            .map_err(|_| err(format!("cwd_loss: teacher_feats[{l}] {:?} must be [B, C, H, W]", tf.dims())))?;
        if (sb, sc, sh, sw) != td {
            return Err(err(format!(
                "cwd_loss: level {l} student shape {:?} != teacher shape {:?}",
                sf.dims(),
                tf.dims()
            )));
        }
        if sb == 0 || sc == 0 || sh == 0 || sw == 0 {
            return Err(err(format!("cwd_loss: level {l} shape [{sb}, {sc}, {sh}, {sw}] must be non-empty")));
        }
        if l > 0 && sb != dims[0][0] {
            return Err(err(format!("cwd_loss: level {l} batch {sb} != level 0 batch {}", dims[0][0])));
        }
        dims[l] = [sb, sc, sh, sw];
    }
    if !cwd_dims_fit(&dims) {
        return Err(err("cwd_loss: feature tensor exceeds 32-bit kernel indexing"));
    }

    if gain == 0.0 {
        let out = Tensor::zeros_with([], DType::F32, dev)?;
        let need = [
            student_feats[0].requires_grad(),
            student_feats[1].requires_grad(),
            student_feats[2].requires_grad(),
        ];
        let specs = [
            (student_feats[0].shape().clone(), student_feats[0].dtype()),
            (student_feats[1].shape().clone(), student_feats[1].dtype()),
            (student_feats[2].shape().clone(), student_feats[2].dtype()),
        ];
        return Tensor::custom_op(
            "cwd_zero_gpu",
            &[&student_feats[0], &student_feats[1], &student_feats[2]],
            out,
            move |_| {
                let mut gs = Vec::with_capacity(3);
                for l in 0..3 {
                    gs.push(if need[l] {
                        Some(Tensor::zeros_with(&specs[l].0, specs[l].1, dev)?)
                    } else {
                        None
                    });
                }
                Ok(gs)
            },
        );
    }

    // Without native `shader-f16`, cast F16 inputs to F32 (preserving autograd on student) before the kernel.
    let no_f16 = !ctx.caps().shader_f16;
    let prep_s = |t: &Tensor| -> Result<Tensor> {
        if no_f16 && t.dtype() == DType::F16 { t.to_dtype(DType::F32) } else { Ok(t.clone()) }
    };
    let prep_t = |t: &Tensor| -> Result<Tensor> {
        let _g = no_grad();
        if no_f16 && t.dtype() == DType::F16 { t.detach().to_dtype(DType::F32) } else { Ok(t.detach()) }
    };
    let s_in = [prep_s(&student_feats[0])?, prep_s(&student_feats[1])?, prep_s(&student_feats[2])?];
    let t_in = [prep_t(&teacher_feats[0])?, prep_t(&teacher_feats[1])?, prep_t(&teacher_feats[2])?];

    let (s0, sb0) = dense(&s_in[0])?;
    let (s1, sb1) = dense(&s_in[1])?;
    let (s2, sb2) = dense(&s_in[2])?;
    let (t0, tb0) = dense(&t_in[0])?;
    let (t1, tb1) = dense(&t_in[1])?;
    let (t2, tb2) = dense(&t_in[2])?;
    let s_dense = [s0, s1, s2];
    let t_dense = [t0, t1, t2];
    let s_bufs = [sb0, sb1, sb2];
    let t_bufs = [tb0, tb1, tb2];

    let bufs = Buffers { ctx: ctx.clone(), device: dev };
    let mut kl_bufs = Vec::with_capacity(3);
    let mut rows = [0usize; 3];
    let mut level_scales = [0.0f32; 3];
    let b = dims[0][0];
    let t2_f64 = f64::from(temp) * f64::from(temp);
    for l in 0..3 {
        let [bl, cl, _, _] = dims[l];
        rows[l] = bl * cl;
        level_scales[l] = (t2_f64 / (bl * cl) as f64) as f32;
        let kl = ctx.alloc(crate::DType::F32.bytes(rows[l])).map_err(gpu)?;
        let s_kdt = kernel_dtype(s_dense[l].dtype(), OP)?;
        let t_kdt = kernel_dtype(t_dense[l].dtype(), OP)?;
        k_feat::cwd_forward_level(&ctx, &s_bufs[l], &t_bufs[l], kl.raw(), dims[l], s_kdt, t_kdt, temp)
            .map_err(gpu)?;
        kl_bufs.push(kl);
    }
    let (total, total_b) = bufs.alloc(DType::F32, &[], false)?;
    let outer_scale = (f64::from(gain) * (b as f64) / 3.0) as f32;
    k_feat::cwd_combine(
        &ctx,
        [kl_bufs[0].raw(), kl_bufs[1].raw(), kl_bufs[2].raw()],
        rows,
        level_scales,
        outer_scale,
        &total_b,
    )
    .map_err(gpu)?;
    drop(kl_bufs);

    let need = [s_in[0].requires_grad(), s_in[1].requires_grad(), s_in[2].requires_grad()];
    let mut op_inputs: Vec<&Tensor> = vec![&s_in[0], &s_in[1], &s_in[2]];
    let mut saved_pairs: [Option<(Tensor, Tensor)>; 3] = [None, None, None];
    for l in 0..3 {
        if need[l] {
            op_inputs.push(&t_dense[l]);
            saved_pairs[l] = Some((s_dense[l].clone(), t_dense[l].clone()));
        }
    }
    let saved = Arc::new(CwdSaved { ctx, device: dev, dims, temp, gain, saved: saved_pairs });
    Tensor::custom_op("cwd_loss_gpu", &op_inputs, total, move |g| saved.backward(g))
}

struct VfmSaved {
    ctx: GpuContext,
    device: Device,
    dims: [usize; 4],
    outer_scale: f32,
    pred: Tensor,
    target: Tensor,
    mask: Tensor,
    denom: Tensor,
}

impl VfmSaved {
    fn backward(&self, g: &Tensor) -> Result<Vec<Option<Tensor>>> {
        const OP: &str = "folo_gpu::distill::vfm_cosine_loss";
        let (_g, gbuf) = prep_upstream_grad(g, self.device, OP)?;
        let bufs = Buffers { ctx: self.ctx.clone(), device: self.device };
        let p_dt = self.pred.dtype();
        let dtypes = [
            kernel_dtype(p_dt, OP)?,
            kernel_dtype(self.target.dtype(), OP)?,
            kernel_dtype(self.mask.dtype(), OP)?,
        ];
        let pb = dense_buffer(&self.pred).ok_or_else(|| err("saved VFM pred tensor is not dense"))?;
        let tb = dense_buffer(&self.target).ok_or_else(|| err("saved VFM target tensor is not dense"))?;
        let mb = dense_buffer(&self.mask).ok_or_else(|| err("saved VFM mask tensor is not dense"))?;
        let db = dense_buffer(&self.denom).ok_or_else(|| err("saved VFM denom tensor is not dense"))?;
        let (dp, dp_b) = bufs.alloc(p_dt, &self.dims, false)?;
        k_feat::vfm_cosine_backward(
            &self.ctx,
            &pb,
            &tb,
            &mb,
            &gbuf,
            &db,
            &dp_b,
            self.dims,
            dtypes,
            self.outer_scale,
        )
        .map_err(gpu)?;
        Ok(vec![Some(dp), None, None])
    }
}

/// Fused GPU masked L2-normalized VFM cosine feature distillation loss (`docs/MODEL.md` §8.9).
///
/// Saves only the original `pred`, `target`, `mask` tensors (in their native `F16` or `F32` dtype) plus
/// the 4-byte scalar `denom` buffer on the autograd tape, with zero `[B, C, H, W]` intermediates and zero
/// host readbacks.
pub fn vfm_cosine_loss(pred: &Tensor, target: &Tensor, mask: &Tensor, gain: f32) -> Result<Tensor> {
    const OP: &str = "folo_gpu::distill::vfm_cosine_loss";
    if !(gain.is_finite() && gain >= 0.0) {
        return Err(err(format!("vfm_cosine_loss: gain must be finite and >= 0, got {gain}")));
    }
    let dev = pred.device();
    if target.device() != dev || mask.device() != dev {
        return Err(Error::DeviceMismatch {
            op: OP,
            lhs: dev,
            rhs: if target.device() != dev { target.device() } else { mask.device() },
        });
    }
    let ctx = context_for(dev).ok_or_else(|| err(format!("{dev} is not a folo-gpu device")))?;
    let _ = kernel_dtype(pred.dtype(), OP)?;
    let _ = kernel_dtype(target.dtype(), OP)?;
    let _ = kernel_dtype(mask.dtype(), OP)?;
    let (b, c, h, w) = pred
        .dims4()
        .map_err(|_| err(format!("vfm_cosine_loss: pred {:?} must be [B, C, H, W]", pred.dims())))?;
    let td = target
        .dims4()
        .map_err(|_| err(format!("vfm_cosine_loss: target {:?} must be [B, C, H, W]", target.dims())))?;
    let md = mask
        .dims4()
        .map_err(|_| err(format!("vfm_cosine_loss: mask {:?} must be [B, 1, H, W]", mask.dims())))?;
    if td != (b, c, h, w) {
        return Err(err(format!(
            "vfm_cosine_loss: target shape {:?} != pred shape {:?}",
            target.dims(),
            pred.dims()
        )));
    }
    if md != (b, 1, h, w) {
        return Err(err(format!(
            "vfm_cosine_loss: mask shape {:?} != expected [{b}, 1, {h}, {w}]",
            mask.dims()
        )));
    }
    if b == 0 || c == 0 || h == 0 || w == 0 {
        return Err(err(format!("vfm_cosine_loss: shape [{b}, {c}, {h}, {w}] must be non-empty")));
    }
    let dims = [b, c, h, w];
    if !vfm_dims_fit(dims) {
        return Err(err("vfm_cosine_loss: feature tensor exceeds 32-bit kernel indexing"));
    }

    if gain == 0.0 {
        let out = Tensor::zeros_with([], DType::F32, dev)?;
        let shape = pred.shape().clone();
        let dt = pred.dtype();
        return Tensor::custom_op("vfm_zero_gpu", &[pred], out, move |_| {
            Ok(vec![Some(Tensor::zeros_with(&shape, dt, dev)?)])
        });
    }

    let no_f16 = !ctx.caps().shader_f16;
    let p_in = if no_f16 && pred.dtype() == DType::F16 { pred.to_dtype(DType::F32)? } else { pred.clone() };
    let (t_in, m_in) = {
        let _g = no_grad();
        (
            if no_f16 && target.dtype() == DType::F16 {
                target.detach().to_dtype(DType::F32)?
            } else {
                target.detach()
            },
            if no_f16 && mask.dtype() == DType::F16 {
                mask.detach().to_dtype(DType::F32)?
            } else {
                mask.detach()
            },
        )
    };

    let (p_dense, pb) = dense(&p_in)?;
    let (t_dense, tb) = dense(&t_in)?;
    let (m_dense, mb) = dense(&m_in)?;
    let dtypes = [
        kernel_dtype(p_dense.dtype(), OP)?,
        kernel_dtype(t_dense.dtype(), OP)?,
        kernel_dtype(m_dense.dtype(), OP)?,
    ];
    let bufs = Buffers { ctx: ctx.clone(), device: dev };
    let (denom, denom_b) = bufs.alloc(DType::F32, &[1], false)?;
    let (total, total_b) = bufs.alloc(DType::F32, &[], false)?;
    let outer_scale = (f64::from(gain) * b as f64) as f32;
    k_feat::vfm_cosine_forward(&ctx, &pb, &tb, &mb, &denom_b, &total_b, dims, dtypes, outer_scale)
        .map_err(gpu)?;

    let saved = Arc::new(VfmSaved {
        ctx,
        device: dev,
        dims,
        outer_scale,
        pred: p_dense,
        target: t_dense.clone(),
        mask: m_dense.clone(),
        denom,
    });
    Tensor::custom_op("vfm_cosine_loss_gpu", &[&p_in, &t_dense, &m_dense], total, move |g| saved.backward(g))
}
