//! Fused `LayerNorm`, `RMSNorm`, `GroupNorm`, `softmax_backward`, `reduce_var`, `BatchNorm`, and
//! `upsample_nearest2d_backward` hooks for [`GpuBackend`].

use folo_core::backend::{Backend, NormAct, RunningUpdate, UnaryOp, View};
use folo_core::{DType as CoreDType, Error, Result, Storage};

use super::GpuBackend;
use super::convert::{Core, kdt, nchw, require_f32, split3};
use super::encode::conv_input;
use super::storage::Dense;
use crate::kernels::{group_norm, layer_norm, norm, pool_grad, reduce, softmax_bwd};
use crate::profile;

pub(super) fn check_norm_float(backend: &GpuBackend, v: &View<'_>, op: &'static str) -> Result<CoreDType> {
    let dtype = v.storage.dtype();
    if dtype != CoreDType::F32 && !(dtype == CoreDType::F16 && backend.computes_f16()) {
        return Err(Error::UnsupportedDType { op, dtype });
    }
    Ok(dtype)
}

fn check_norm_param(
    backend: &GpuBackend,
    p: &View<'_>,
    x_dtype: CoreDType,
    expected_len: usize,
    op: &'static str,
) -> Result<()> {
    backend.buf(p)?;
    let pdt = p.storage.dtype();
    match pdt {
        CoreDType::F32 => {}
        CoreDType::F16 if x_dtype == CoreDType::F16 && backend.computes_f16() => {}
        CoreDType::F16 => return Err(Error::DTypeMismatch { op, expected: CoreDType::F32, got: pdt }),
        _ => return Err(Error::UnsupportedDType { op, dtype: pdt }),
    }
    backend.check_fits(p, op)?;
    if p.shape().dims() != [expected_len] {
        return Err(Error::ShapeMismatch {
            op,
            lhs: folo_core::Shape::new(&[expected_len]),
            rhs: p.shape().clone(),
        });
    }
    Ok(())
}

pub(super) fn check_norm_views(
    backend: &GpuBackend,
    x: &View<'_>,
    params: &[Option<&View<'_>>],
    op: &'static str,
) -> Result<(usize, usize, CoreDType)> {
    backend.buf(x)?;
    let dtype = check_norm_float(backend, x, op)?;
    backend.check_fits(x, op)?;
    let Some(&d) = x.shape().dims().last() else {
        return Err(Error::InvalidShape { op, shape: x.shape().clone(), msg: "needs rank >= 1".into() });
    };
    if d == 0 {
        return Err(Error::InvalidShape {
            op,
            shape: x.shape().clone(),
            msg: "last dimension must be non-zero".into(),
        });
    }
    for p in params.iter().flatten() {
        check_norm_param(backend, p, dtype, d, op)?;
    }
    Ok((x.layout.numel() / d, d, dtype))
}

fn check_norm_bwd_views(
    backend: &GpuBackend,
    x: &View<'_>,
    grad: &View<'_>,
    weight: Option<&View<'_>>,
    stats: &[&View<'_>],
    op: &'static str,
    stats_msg: &str,
) -> Result<(usize, usize, CoreDType)> {
    let (outer, d, dtype) = check_norm_views(backend, x, &[weight], op)?;
    backend.buf(grad)?;
    if grad.storage.dtype() != dtype {
        return Err(Error::DTypeMismatch { op, expected: dtype, got: grad.storage.dtype() });
    }
    backend.check_fits(grad, op)?;
    if grad.shape() != x.shape() {
        return Err(Error::ShapeMismatch { op, lhs: x.shape().clone(), rhs: grad.shape().clone() });
    }
    for s in stats {
        backend.buf(s)?;
        require_f32(s, op)?;
        backend.check_fits(s, op)?;
        if s.layout.numel() != outer {
            return Err(Error::InvalidShape { op, shape: s.shape().clone(), msg: stats_msg.into() });
        }
    }
    Ok((outer, d, dtype))
}

fn check_group_norm_views(
    backend: &GpuBackend,
    x: &View<'_>,
    num_groups: usize,
    params: &[Option<&View<'_>>],
    op: &'static str,
) -> Result<(usize, usize, usize, CoreDType)> {
    backend.buf(x)?;
    let dtype = check_norm_float(backend, x, op)?;
    backend.check_fits(x, op)?;
    if x.shape().rank() != 4 {
        return Err(Error::InvalidShape {
            op,
            shape: x.shape().clone(),
            msg: "expected NCHW (rank 4)".into(),
        });
    }
    let (n, c, h, w) = nchw(x.shape());
    if num_groups == 0 {
        return Err(Error::InvalidArgument { op, msg: "num_groups must be positive".into() });
    }
    if c == 0 {
        return Err(Error::InvalidShape {
            op,
            shape: x.shape().clone(),
            msg: "channel dimension must be non-zero".into(),
        });
    }
    if !c.is_multiple_of(num_groups) {
        return Err(Error::InvalidArgument {
            op,
            msg: format!("channels {c} must be divisible by num_groups {num_groups}"),
        });
    }
    if h == 0 || w == 0 {
        return Err(Error::InvalidShape {
            op,
            shape: x.shape().clone(),
            msg: "spatial dimensions must be non-zero".into(),
        });
    }
    let hw = h.checked_mul(w).ok_or_else(|| Error::InvalidShape {
        op,
        shape: x.shape().clone(),
        msg: "spatial size overflow".into(),
    })?;
    for p in params.iter().flatten() {
        check_norm_param(backend, p, dtype, c, op)?;
    }
    Ok((n, c, hw, dtype))
}

pub(super) fn dense_param<'a>(
    dense: &'a Option<Dense<'a>>,
    view: &Option<View<'_>>,
) -> Option<(&'a wgpu::Buffer, crate::DType)> {
    dense.as_ref().zip(view.as_ref()).map(|(d, v)| (d.raw(), kdt(v.storage.dtype())))
}

fn gn_act(act: NormAct) -> group_norm::GroupNormAct {
    match act {
        NormAct::None => group_norm::GroupNormAct::None,
        NormAct::Gelu => group_norm::GroupNormAct::Gelu,
        NormAct::Silu => group_norm::GroupNormAct::Silu,
    }
}

fn check_film_param(
    backend: &GpuBackend,
    p: &View<'_>,
    x_dtype: CoreDType,
    n: usize,
    c: usize,
    op: &'static str,
) -> Result<()> {
    backend.buf(p)?;
    let pdt = p.storage.dtype();
    match pdt {
        CoreDType::F32 => {}
        CoreDType::F16 if x_dtype == CoreDType::F16 && backend.computes_f16() => {}
        CoreDType::F16 => return Err(Error::DTypeMismatch { op, expected: CoreDType::F32, got: pdt }),
        _ => return Err(Error::UnsupportedDType { op, dtype: pdt }),
    }
    backend.check_fits(p, op)?;
    let dims = p.shape().dims();
    if dims != [n, c] && dims != [n, c, 1, 1] {
        return Err(Error::ShapeMismatch { op, lhs: folo_core::Shape::new(&[n, c]), rhs: p.shape().clone() });
    }
    Ok(())
}

fn film_buf<'a>(
    prepared: &'a Option<(Dense<'a>, usize, usize)>,
    view: &Option<View<'_>>,
) -> Option<group_norm::FilmBuf<'a>> {
    prepared.as_ref().zip(view.as_ref()).map(|((d, offset, row_stride), v)| group_norm::FilmBuf {
        buf: d.raw(),
        dtype: kdt(v.storage.dtype()),
        offset: *offset,
        row_stride: *row_stride,
    })
}

impl GpuBackend {
    pub(super) fn run_norm_fwd(
        &self,
        op: &'static str,
        x: View<'_>,
        weight: Option<View<'_>>,
        bias: Option<View<'_>>,
        eps: f32,
        is_layer: bool,
    ) -> Result<(Storage, Option<Storage>, Storage)> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(Error::InvalidArgument {
                op,
                msg: format!("eps must be finite and >= 0 (got {eps})"),
            });
        }
        let params: &[Option<&View<'_>>] =
            if is_layer { &[weight.as_ref(), bias.as_ref()] } else { &[weight.as_ref()] };
        let (outer, d, dtype) = check_norm_views(self, &x, params, op)?;
        let _p = profile::scope(|| format!("{op} {outer}x{d} {dtype:?}"));
        let len = x.layout.numel();
        let (y, rstd) = (self.alloc(dtype, len)?, self.alloc(CoreDType::F32, outer)?);
        let mean = is_layer.then(|| self.alloc(CoreDType::F32, outer)).transpose()?;
        if len > 0 {
            let (xd, wd) = (self.dense(&x)?, self.dense_opt(&weight)?);
            let w_arg = dense_param(&wd, &weight);
            if let Some(m) = &mean {
                let bd = self.dense_opt(&bias)?;
                let b_arg = dense_param(&bd, &bias);
                layer_norm::layer_norm_forward_typed(
                    &self.ctx,
                    xd.raw(),
                    w_arg,
                    b_arg,
                    y.raw(),
                    m.raw(),
                    rstd.raw(),
                    outer,
                    d,
                    eps,
                    kdt(dtype),
                )
                .core()?;
            } else {
                layer_norm::rms_norm_forward_typed(
                    &self.ctx,
                    xd.raw(),
                    w_arg,
                    y.raw(),
                    rstd.raw(),
                    outer,
                    d,
                    eps,
                    kdt(dtype),
                )
                .core()?;
            }
        }
        Ok((
            self.wrap(dtype, len, y),
            mean.map(|m| self.wrap(CoreDType::F32, outer, m)),
            self.wrap(CoreDType::F32, outer, rstd),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_norm_bwd(
        &self,
        op: &'static str,
        x: View<'_>,
        grad: View<'_>,
        weight: Option<View<'_>>,
        mean: Option<View<'_>>,
        rstd: View<'_>,
        need_weight: bool,
        need_bias: bool,
    ) -> Result<(Storage, Option<Storage>, Option<Storage>)> {
        let (outer, d, dtype) = match &mean {
            Some(m) => check_norm_bwd_views(
                self,
                &x,
                &grad,
                weight.as_ref(),
                &[m, &rstd],
                op,
                "stats length mismatch",
            )?,
            None => {
                check_norm_bwd_views(self, &x, &grad, weight.as_ref(), &[&rstd], op, "rstd length mismatch")?
            }
        };
        let _p = profile::scope(|| format!("{op} {outer}x{d} {dtype:?}"));
        let len = x.layout.numel();
        let dx = self.alloc(dtype, len)?;
        let dw = need_weight.then(|| self.alloc(CoreDType::F32, d)).transpose()?;
        let db = need_bias.then(|| self.alloc(CoreDType::F32, d)).transpose()?;
        let (xd, gd, rd, wd) =
            (self.dense(&x)?, self.dense(&grad)?, self.dense(&rstd)?, self.dense_opt(&weight)?);
        let (w_arg, dw_raw) = (dense_param(&wd, &weight), dw.as_ref().map(|b| b.raw()));
        if let Some(m) = mean {
            let md = self.dense(&m)?;
            layer_norm::layer_norm_backward_typed(
                &self.ctx,
                xd.raw(),
                gd.raw(),
                w_arg,
                md.raw(),
                rd.raw(),
                dx.raw(),
                dw_raw,
                db.as_ref().map(|b| b.raw()),
                outer,
                d,
                kdt(dtype),
            )
            .core()?;
        } else {
            layer_norm::rms_norm_backward_typed(
                &self.ctx,
                xd.raw(),
                gd.raw(),
                w_arg,
                rd.raw(),
                dx.raw(),
                dw_raw,
                outer,
                d,
                kdt(dtype),
            )
            .core()?;
        }
        Ok((
            self.wrap(dtype, len, dx),
            dw.map(|b| self.wrap(CoreDType::F32, d, b)),
            db.map(|b| self.wrap(CoreDType::F32, d, b)),
        ))
    }

    pub(super) fn run_group_norm_fwd(
        &self,
        x: View<'_>,
        num_groups: usize,
        weight: Option<View<'_>>,
        bias: Option<View<'_>>,
        eps: f32,
    ) -> Result<(Storage, Storage)> {
        let op = "group_norm";
        if !eps.is_finite() || eps < 0.0 {
            return Err(Error::InvalidArgument {
                op,
                msg: format!("eps must be finite and >= 0 (got {eps})"),
            });
        }
        let (n, c, hw, dtype) =
            check_group_norm_views(self, &x, num_groups, &[weight.as_ref(), bias.as_ref()], op)?;
        let _p = profile::scope(|| format!("gn_fwd {n}x{c}x{hw} g={num_groups} {dtype:?}"));
        let len = x.layout.numel();
        let stats_len = n.checked_mul(num_groups).and_then(|ng| ng.checked_mul(3)).ok_or_else(|| {
            Error::InvalidShape { op, shape: x.shape().clone(), msg: "stats size overflow".into() }
        })?;
        let (y, stats) = (self.alloc(dtype, len)?, self.alloc(CoreDType::F32, stats_len)?);
        if len > 0 {
            let (xd, wd, bd) = (self.dense(&x)?, self.dense_opt(&weight)?, self.dense_opt(&bias)?);
            group_norm::group_norm_forward_typed(
                &self.ctx,
                xd.raw(),
                dense_param(&wd, &weight),
                dense_param(&bd, &bias),
                y.raw(),
                stats.raw(),
                n,
                c,
                hw,
                num_groups,
                eps,
                kdt(dtype),
            )
            .core()?;
        }
        Ok((self.wrap(dtype, len, y), self.wrap(CoreDType::F32, stats_len, stats)))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_group_norm_bwd(
        &self,
        x: View<'_>,
        grad: View<'_>,
        num_groups: usize,
        weight: Option<View<'_>>,
        stats: View<'_>,
        need_x: bool,
        need_weight: bool,
        need_bias: bool,
    ) -> Result<(Option<Storage>, Option<Storage>, Option<Storage>)> {
        let op = "group_norm_backward";
        let (n, c, hw, dtype) = check_group_norm_views(self, &x, num_groups, &[weight.as_ref()], op)?;
        self.buf(&grad)?;
        if grad.storage.dtype() != dtype {
            return Err(Error::DTypeMismatch { op, expected: dtype, got: grad.storage.dtype() });
        }
        self.check_fits(&grad, op)?;
        if grad.shape() != x.shape() {
            return Err(Error::ShapeMismatch { op, lhs: x.shape().clone(), rhs: grad.shape().clone() });
        }
        let ng = n * num_groups;
        let stats_len = ng.checked_mul(3).ok_or_else(|| Error::InvalidShape {
            op,
            shape: stats.shape().clone(),
            msg: "stats size overflow".into(),
        })?;
        self.buf(&stats)?;
        require_f32(&stats, op)?;
        self.check_fits(&stats, op)?;
        if stats.layout.numel() != stats_len {
            return Err(Error::InvalidShape {
                op,
                shape: stats.shape().clone(),
                msg: "stats length mismatch".into(),
            });
        }
        let _p = profile::scope(|| format!("gn_bwd {n}x{c}x{hw} g={num_groups} {dtype:?}"));
        let len = x.layout.numel();
        let dx = need_x.then(|| self.alloc(dtype, len)).transpose()?;
        let dw = need_weight.then(|| self.alloc(CoreDType::F32, c)).transpose()?;
        let db = need_bias.then(|| self.alloc(CoreDType::F32, c)).transpose()?;
        if need_x || need_weight || need_bias {
            let (xd, gd, sd, wd) =
                (self.dense(&x)?, self.dense(&grad)?, self.dense(&stats)?, self.dense_opt(&weight)?);
            group_norm::group_norm_backward_typed(
                &self.ctx,
                xd.raw(),
                gd.raw(),
                dense_param(&wd, &weight),
                sd.raw(),
                dx.as_ref().map(|b| b.raw()),
                dw.as_ref().map(|b| b.raw()),
                db.as_ref().map(|b| b.raw()),
                n,
                c,
                hw,
                num_groups,
                kdt(dtype),
            )
            .core()?;
        }
        Ok((
            dx.map(|b| self.wrap(dtype, len, b)),
            dw.map(|b| self.wrap(CoreDType::F32, c, b)),
            db.map(|b| self.wrap(CoreDType::F32, c, b)),
        ))
    }

    fn film_view<'a>(&self, v: &'a View<'a>, n: usize, c: usize) -> Result<(Dense<'a>, usize, usize)> {
        if n == 0 {
            return Ok((Dense::Borrowed(self.buf(v)?), 0, c));
        }
        let st = v.layout.strides();
        let (s_n, s_c) = (st[0], st[1]);
        let off = v.layout.offset();
        let row_stride = if n > 1 { s_n } else { 0 };
        let span =
            (n - 1).checked_mul(row_stride).and_then(|s| s.checked_add(c)).and_then(|s| s.checked_add(off));
        if (c == 1 || s_c == 1) && span.is_some_and(|s| s < (1usize << 31)) {
            return Ok((Dense::Borrowed(self.buf(v)?), off, row_stride));
        }
        Ok((self.dense(v)?, 0, c))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_group_norm_film_act_fwd(
        &self,
        x: View<'_>,
        num_groups: usize,
        weight: Option<View<'_>>,
        bias: Option<View<'_>>,
        film_scale: Option<View<'_>>,
        film_shift: Option<View<'_>>,
        eps: f32,
        act: NormAct,
    ) -> Result<(Storage, Storage)> {
        let op = "group_norm_film_act";
        if !eps.is_finite() || eps < 0.0 {
            return Err(Error::InvalidArgument {
                op,
                msg: format!("eps must be finite and >= 0 (got {eps})"),
            });
        }
        let (n, c, hw, dtype) =
            check_group_norm_views(self, &x, num_groups, &[weight.as_ref(), bias.as_ref()], op)?;
        for fp in [film_scale.as_ref(), film_shift.as_ref()].into_iter().flatten() {
            check_film_param(self, fp, dtype, n, c, op)?;
        }
        let has_film = film_scale.is_some() || film_shift.is_some();
        let need_slots = if has_film { 7 } else { 5 };
        if self.ctx.caps().max_storage_buffers < need_slots {
            return Err(Error::NotSupported { op, backend: super::BACKEND_NAME });
        }
        let _p = profile::scope(|| {
            format!("gn_film_act_fwd {n}x{c}x{hw} g={num_groups} {act:?} film={has_film} {dtype:?}")
        });
        let len = x.layout.numel();
        let stats_len = n.checked_mul(num_groups).and_then(|ng| ng.checked_mul(3)).ok_or_else(|| {
            Error::InvalidShape { op, shape: x.shape().clone(), msg: "stats size overflow".into() }
        })?;
        let (y, stats) = (self.alloc(dtype, len)?, self.alloc(CoreDType::F32, stats_len)?);
        if len > 0 {
            let (xd, wd, bd) = (self.dense(&x)?, self.dense_opt(&weight)?, self.dense_opt(&bias)?);
            let fsd = film_scale.as_ref().map(|v| self.film_view(v, n, c)).transpose()?;
            let fbd = film_shift.as_ref().map(|v| self.film_view(v, n, c)).transpose()?;
            group_norm::group_norm_film_act_forward(
                &self.ctx,
                xd.raw(),
                dense_param(&wd, &weight),
                dense_param(&bd, &bias),
                film_buf(&fsd, &film_scale),
                film_buf(&fbd, &film_shift),
                y.raw(),
                stats.raw(),
                n,
                c,
                hw,
                num_groups,
                eps,
                gn_act(act),
                kdt(dtype),
            )
            .core()?;
        }
        Ok((self.wrap(dtype, len, y), self.wrap(CoreDType::F32, stats_len, stats)))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_group_norm_film_act_bwd(
        &self,
        x: View<'_>,
        grad: View<'_>,
        num_groups: usize,
        weight: Option<View<'_>>,
        bias: Option<View<'_>>,
        film_scale: Option<View<'_>>,
        film_shift: Option<View<'_>>,
        stats: View<'_>,
        act: NormAct,
        need: [bool; 5],
    ) -> Result<[Option<Storage>; 5]> {
        let op = "group_norm_film_act_backward";
        let (n, c, hw, dtype) =
            check_group_norm_views(self, &x, num_groups, &[weight.as_ref(), bias.as_ref()], op)?;
        for fp in [film_scale.as_ref(), film_shift.as_ref()].into_iter().flatten() {
            check_film_param(self, fp, dtype, n, c, op)?;
        }
        self.buf(&grad)?;
        if grad.storage.dtype() != dtype {
            return Err(Error::DTypeMismatch { op, expected: dtype, got: grad.storage.dtype() });
        }
        self.check_fits(&grad, op)?;
        if grad.shape() != x.shape() {
            return Err(Error::ShapeMismatch { op, lhs: x.shape().clone(), rhs: grad.shape().clone() });
        }
        let ng = n * num_groups;
        let stats_len = ng.checked_mul(3).ok_or_else(|| Error::InvalidShape {
            op,
            shape: stats.shape().clone(),
            msg: "stats size overflow".into(),
        })?;
        self.buf(&stats)?;
        require_f32(&stats, op)?;
        self.check_fits(&stats, op)?;
        if stats.layout.numel() != stats_len {
            return Err(Error::InvalidShape {
                op,
                shape: stats.shape().clone(),
                msg: "stats length mismatch".into(),
            });
        }
        let [need_x, need_w, need_b, need_fs, need_fb] = need;
        let has_film = film_scale.is_some() || film_shift.is_some() || need_fs || need_fb;
        let need_slots = if has_film {
            8
        } else if act != NormAct::None {
            7
        } else {
            5
        };
        if self.ctx.caps().max_storage_buffers < need_slots {
            return Err(Error::NotSupported { op, backend: super::BACKEND_NAME });
        }
        let _p = profile::scope(|| {
            format!("gn_film_act_bwd {n}x{c}x{hw} g={num_groups} {act:?} film={has_film} {dtype:?}")
        });
        let len = x.layout.numel();
        let nc = n * c;
        let dx = need_x.then(|| self.alloc(dtype, len)).transpose()?;
        let dw = need_w.then(|| self.alloc(CoreDType::F32, c)).transpose()?;
        let db = need_b.then(|| self.alloc(CoreDType::F32, c)).transpose()?;
        let dfs = need_fs.then(|| self.alloc(CoreDType::F32, nc)).transpose()?;
        let dfb = need_fb.then(|| self.alloc(CoreDType::F32, nc)).transpose()?;
        if need.iter().any(|&v| v) {
            let (xd, gd, sd, wd, bd) = (
                self.dense(&x)?,
                self.dense(&grad)?,
                self.dense(&stats)?,
                self.dense_opt(&weight)?,
                self.dense_opt(&bias)?,
            );
            let fsd = film_scale.as_ref().map(|v| self.film_view(v, n, c)).transpose()?;
            let fbd = film_shift.as_ref().map(|v| self.film_view(v, n, c)).transpose()?;
            group_norm::group_norm_film_act_backward(
                &self.ctx,
                xd.raw(),
                gd.raw(),
                dense_param(&wd, &weight),
                dense_param(&bd, &bias),
                film_buf(&fsd, &film_scale),
                film_buf(&fbd, &film_shift),
                sd.raw(),
                dx.as_ref().map(|b| b.raw()),
                dw.as_ref().map(|b| b.raw()),
                db.as_ref().map(|b| b.raw()),
                dfs.as_ref().map(|b| b.raw()),
                dfb.as_ref().map(|b| b.raw()),
                n,
                c,
                hw,
                num_groups,
                gn_act(act),
                kdt(dtype),
            )
            .core()?;
        }
        Ok([
            dx.map(|b| self.wrap(dtype, len, b)),
            dw.map(|b| self.wrap(CoreDType::F32, c, b)),
            db.map(|b| self.wrap(CoreDType::F32, c, b)),
            dfs.map(|b| self.wrap(CoreDType::F32, nc, b)),
            dfb.map(|b| self.wrap(CoreDType::F32, nc, b)),
        ])
    }

    pub(super) fn run_softmax_backward(
        &self,
        y: View<'_>,
        grad: View<'_>,
        dim: usize,
        log: bool,
    ) -> Result<Storage> {
        let (op, dtype) = ("softmax_backward", y.storage.dtype());
        if dtype != CoreDType::F32 && !(dtype == CoreDType::F16 && self.computes_f16()) {
            return Err(Error::UnsupportedDType { op, dtype });
        }
        if grad.storage.dtype() != dtype {
            return Err(Error::DTypeMismatch { op, expected: dtype, got: grad.storage.dtype() });
        }
        if grad.shape() != y.shape() {
            return Err(Error::ShapeMismatch { op, lhs: y.shape().clone(), rhs: grad.shape().clone() });
        }
        if dim >= y.shape().rank() {
            return Err(Error::DimOutOfRange { op, dim: dim as isize, rank: y.shape().rank() });
        }
        self.check_fits(&y, op)?;
        self.check_fits(&grad, op)?;
        let _p = profile::scope(|| format!("softmax_bwd {:?} dim {dim}", y.shape().dims()));
        self.alloc_wrap_nonempty(dtype, y.layout.numel(), |out| {
            let (yd, gd) = (self.dense(&y)?, self.dense(&grad)?);
            let dims = split3(y.shape().dims(), dim);
            softmax_bwd::softmax_backward_dim(&self.ctx, yd.raw(), gd.raw(), out, dims, log, kdt(dtype))
                .core()
        })
    }

    pub(super) fn run_reduce_var(&self, x: View<'_>, dim: usize, unbiased: bool) -> Result<Storage> {
        let op = "reduce_var";
        require_f32(&x, op)?;
        self.check_fits(&x, op)?;
        if dim >= x.shape().rank() {
            return Err(Error::DimOutOfRange { op, dim: dim as isize, rank: x.shape().rank() });
        }
        let dims = split3(x.shape().dims(), dim);
        let _p = profile::scope(|| format!("reduce_var {:?} dim {dim}", x.shape().dims()));
        self.alloc_wrap_nonempty(CoreDType::F32, dims.0 * dims.2, |out| {
            let xd = self.dense(&x)?;
            reduce::reduce_var(&self.ctx, xd.raw(), out, dims, unbiased).core()
        })
    }

    fn bn_view<'a>(&self, v: &'a View<'a>, d: &norm::BnDesc) -> Result<(Dense<'a>, usize, usize)> {
        if let Some(ci) = conv_input(v) {
            let span =
                d.n.saturating_sub(1)
                    .checked_mul(ci.n_stride)
                    .and_then(|s| s.checked_add(d.c * d.hw))
                    .and_then(|s| s.checked_add(ci.offset));
            let aligned_ok =
                !d.hw.is_multiple_of(4) || (ci.offset.is_multiple_of(4) && ci.n_stride.is_multiple_of(4));
            if aligned_ok && span.is_some_and(|s| s < (1usize << 31)) {
                return Ok((Dense::Borrowed(self.buf(v)?), ci.offset, ci.n_stride));
            }
        }
        Ok((self.dense(v)?, 0, d.c * d.hw))
    }

    fn bn_alloc_triple(
        &self,
        x: &View<'_>,
        c: usize,
        f: impl FnOnce(&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer) -> Result<()>,
    ) -> Result<(Storage, Storage, Storage)> {
        let (len, dtype) = (x.layout.numel(), x.storage.dtype());
        let (a, b, e) =
            (self.alloc(dtype, len)?, self.alloc(CoreDType::F32, c)?, self.alloc(CoreDType::F32, c)?);
        f(a.raw(), b.raw(), e.raw())?;
        Ok((self.wrap(dtype, len, a), self.wrap(CoreDType::F32, c, b), self.wrap(CoreDType::F32, c, e)))
    }

    pub(super) fn run_batch_norm_act(
        &self,
        x: View<'_>,
        weight: View<'_>,
        bias: View<'_>,
        eps: f32,
        act: Option<UnaryOp>,
        running: Option<RunningUpdate<'_>>,
    ) -> Result<(Storage, Storage, Storage)> {
        let d = self.bn_desc(&x, act, "batch_norm_act")?;
        let _p = profile::scope(|| format!("bn_fwd {:?} {:?}", x.shape().dims(), d.dtype));
        self.bn_alloc_triple(&x, d.c, |y, mean, invstd| {
            let ((xd, x_off, x_ns), wd, bd) =
                (self.bn_view(&x, &d)?, self.dense(&weight)?, self.dense(&bias)?);
            let run = running
                .map(|r| -> Result<_> {
                    Ok(norm::BnRunning {
                        mean: self.storage_buf(r.mean)?,
                        var: self.storage_buf(r.var)?,
                        momentum: r.momentum,
                    })
                })
                .transpose()?;
            norm::batch_norm_forward_strided(
                &self.ctx,
                &d,
                norm::BnView { buf: xd.raw(), offset: x_off, n_stride: x_ns },
                wd.raw(),
                bd.raw(),
                eps,
                run,
                y,
                mean,
                invstd,
            )
            .core()
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_batch_norm_act_backward(
        &self,
        x: View<'_>,
        grad: View<'_>,
        weight: View<'_>,
        bias: View<'_>,
        mean: View<'_>,
        invstd: View<'_>,
        act: Option<UnaryOp>,
    ) -> Result<(Storage, Storage, Storage)> {
        let d = self.bn_desc(&x, act, "batch_norm_act_backward")?;
        let _p = profile::scope(|| format!("bn_bwd {:?} {:?}", x.shape().dims(), d.dtype));
        self.bn_alloc_triple(&x, d.c, |dx, dw, db| {
            let ((xd, x_off, x_ns), (gd, g_off, g_ns)) = (self.bn_view(&x, &d)?, self.bn_view(&grad, &d)?);
            let (wd, bd, md, id) =
                (self.dense(&weight)?, self.dense(&bias)?, self.dense(&mean)?, self.dense(&invstd)?);
            norm::batch_norm_backward_strided(
                &self.ctx,
                &d,
                norm::BnView { buf: xd.raw(), offset: x_off, n_stride: x_ns },
                norm::BnView { buf: gd.raw(), offset: g_off, n_stride: g_ns },
                wd.raw(),
                bd.raw(),
                md.raw(),
                id.raw(),
                dx,
                dw,
                db,
            )
            .core()
        })
    }

    pub(super) fn run_upsample_nearest2d_backward(
        &self,
        grad: View<'_>,
        scale: [usize; 2],
    ) -> Result<Storage> {
        let _p = profile::scope(|| format!("upsample_bwd {:?}", grad.shape().dims()));
        let dtype = grad.storage.dtype();
        let (n, c, oh, ow) = nchw(grad.shape());
        let (h, w) = (oh / scale[0], ow / scale[1]);
        self.alloc_wrap(dtype, n * c * h * w, |out| {
            if scale == [2, 2]
                && let Some(ci) = conv_input(&grad)
                && pool_grad::try_upsample_2x2_backward_strided(
                    &self.ctx,
                    self.buf(&grad)?,
                    (ci.offset, ci.n_stride),
                    out,
                    (n, c, h, w),
                    kdt(dtype),
                )
                .core()?
            {
                return Ok(());
            }
            let gd = self.dense(&grad)?;
            pool_grad::upsample_nearest2d_backward(
                &self.ctx,
                gd.raw(),
                out,
                (n * c, h, w),
                (scale[0], scale[1]),
                kdt(dtype),
            )
            .core()
        })
    }
}
