//! Fused `LayerNorm`, `RMSNorm`, `GroupNorm`, `softmax_backward`, `reduce_var`, `BatchNorm`, and
//! `upsample_nearest2d_backward` hooks for [`GpuBackend`].

use folo_core::backend::{NormAct, RunningUpdate, UnaryOp, View};
use folo_core::{DType as CoreDType, Result, Storage};

use super::GpuBackend;
use super::convert::{Core, kdt, nchw, require_f32, split3};
use super::encode::conv_input;
use super::storage::Dense;
use super::validate::{
    check_dim_in_range, check_dtype_eq, check_eps, check_film_shape, check_min_storage_buffers,
    check_same_shape, checked_mul_shape, inv_arg, inv_shape,
};
use crate::kernels::{group_norm, layer_norm, norm, pool_grad, reduce, softmax_bwd};
use crate::profile;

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
    fn check_norm_bwd_views(
        &self,
        x: &View<'_>,
        grad: &View<'_>,
        weight: Option<&View<'_>>,
        stats: &[&View<'_>],
        op: &'static str,
        stats_msg: &str,
    ) -> Result<(usize, usize, CoreDType)> {
        let (outer, d, dtype) = self.check_norm_views(x, &[weight], op)?;
        self.check_matching_grad(x, grad, dtype, op)?;
        for s in stats {
            self.check_f32_stats(s, outer, op, stats_msg)?;
        }
        Ok((outer, d, dtype))
    }

    fn check_group_norm_views(
        &self,
        x: &View<'_>,
        num_groups: usize,
        params: &[Option<&View<'_>>],
        film: &[Option<&View<'_>>],
        op: &'static str,
    ) -> Result<(usize, usize, usize, CoreDType)> {
        self.buf(x)?;
        let dtype = self.check_float(x, op)?;
        self.check_fits(x, op)?;
        if x.shape().rank() != 4 {
            return Err(inv_shape(op, x.shape(), "expected NCHW (rank 4)"));
        }
        let (n, c, h, w) = nchw(x.shape());
        if num_groups == 0 {
            return Err(inv_arg(op, "num_groups must be positive"));
        }
        if c == 0 {
            return Err(inv_shape(op, x.shape(), "channel dimension must be non-zero"));
        }
        if !c.is_multiple_of(num_groups) {
            return Err(inv_arg(op, format!("channels {c} must be divisible by num_groups {num_groups}")));
        }
        if h == 0 || w == 0 {
            return Err(inv_shape(op, x.shape(), "spatial dimensions must be non-zero"));
        }
        let hw = checked_mul_shape(op, x.shape(), h, w, "spatial size overflow")?;
        for p in params.iter().flatten() {
            self.check_norm_param(p, dtype, c, op)?;
        }
        for fp in film.iter().flatten() {
            self.check_norm_param_dtype(fp, dtype, op)?;
            check_film_shape(op, fp.shape(), n, c)?;
        }
        Ok((n, c, hw, dtype))
    }

    pub(super) fn run_norm_fwd(
        &self,
        op: &'static str,
        x: View<'_>,
        weight: Option<View<'_>>,
        bias: Option<View<'_>>,
        eps: f32,
        is_layer: bool,
    ) -> Result<(Storage, Option<Storage>, Storage)> {
        check_eps(eps, op)?;
        let params: &[Option<&View<'_>>] =
            if is_layer { &[weight.as_ref(), bias.as_ref()] } else { &[weight.as_ref()] };
        let (outer, d, dtype) = self.check_norm_views(&x, params, op)?;
        let _p = profile::scope(|| format!("{op} {outer}x{d} {dtype:?}"));
        let len = x.layout.numel();
        let (y, rstd) = (self.alloc(dtype, len)?, self.alloc(CoreDType::F32, outer)?);
        let mean = self.alloc_opt(is_layer, CoreDType::F32, outer)?;
        if len > 0 {
            let (xd, wd) = (self.dense(&x)?, self.dense_opt(&weight)?);
            let w_arg = dense_param(&wd, &weight);
            if let Some(m) = &mean {
                let bd = self.dense_opt(&bias)?;
                layer_norm::layer_norm_forward_typed(
                    &self.ctx,
                    xd.raw(),
                    w_arg,
                    dense_param(&bd, &bias),
                    y.raw(),
                    m.raw(),
                    rstd.raw(),
                    outer,
                    d,
                    eps,
                    kdt(dtype),
                )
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
            }
            .core()?;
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
            Some(m) => self.check_norm_bwd_views(
                &x,
                &grad,
                weight.as_ref(),
                &[m, &rstd],
                op,
                "stats length mismatch",
            )?,
            None => {
                self.check_norm_bwd_views(&x, &grad, weight.as_ref(), &[&rstd], op, "rstd length mismatch")?
            }
        };
        let _p = profile::scope(|| format!("{op} {outer}x{d} {dtype:?}"));
        let len = x.layout.numel();
        let dx = self.alloc(dtype, len)?;
        let [dw, db] = self.alloc_outs([(need_weight, CoreDType::F32, d), (need_bias, CoreDType::F32, d)])?;
        let (xd, gd, rd, wd) =
            (self.dense(&x)?, self.dense(&grad)?, self.dense(&rstd)?, self.dense_opt(&weight)?);
        let w_arg = dense_param(&wd, &weight);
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
                dw.raw(),
                db.raw(),
                outer,
                d,
                kdt(dtype),
            )
        } else {
            layer_norm::rms_norm_backward_typed(
                &self.ctx,
                xd.raw(),
                gd.raw(),
                w_arg,
                rd.raw(),
                dx.raw(),
                dw.raw(),
                outer,
                d,
                kdt(dtype),
            )
        }
        .core()?;
        let [dw, db] = self.wrap_outs([dw, db]);
        Ok((self.wrap(dtype, len, dx), dw, db))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_group_norm_fwd_impl(
        &self,
        op: &'static str,
        x: View<'_>,
        num_groups: usize,
        weight: Option<View<'_>>,
        bias: Option<View<'_>>,
        film_scale: Option<View<'_>>,
        film_shift: Option<View<'_>>,
        eps: f32,
        act: NormAct,
    ) -> Result<(Storage, Storage)> {
        check_eps(eps, op)?;
        let (n, c, hw, dtype) = self.check_group_norm_views(
            &x,
            num_groups,
            &[weight.as_ref(), bias.as_ref()],
            &[film_scale.as_ref(), film_shift.as_ref()],
            op,
        )?;
        let has_film = film_scale.is_some() || film_shift.is_some();
        if op == "group_norm_film_act" || has_film || act != NormAct::None {
            check_min_storage_buffers(&self.ctx, if has_film { 7 } else { 5 }, op)?;
        }
        let _p = profile::scope(|| format!("{op} {n}x{c}x{hw} g={num_groups} {act:?} {dtype:?}"));
        let len = x.layout.numel();
        let ng = checked_mul_shape(op, x.shape(), n, num_groups, "stats size overflow")?;
        let stats_len = checked_mul_shape(op, x.shape(), ng, 3, "stats size overflow")?;
        let (y, stats) = (self.alloc(dtype, len)?, self.alloc(CoreDType::F32, stats_len)?);
        if len > 0 {
            let (xd, wd, bd) = (self.dense(&x)?, self.dense_opt(&weight)?, self.dense_opt(&bias)?);
            let fsd = self.strided_row_opt(&film_scale, n, c, false, false)?;
            let fbd = self.strided_row_opt(&film_shift, n, c, false, false)?;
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
    pub(super) fn run_group_norm_bwd_impl(
        &self,
        op: &'static str,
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
        let (n, c, hw, dtype) = self.check_group_norm_views(
            &x,
            num_groups,
            &[weight.as_ref(), bias.as_ref()],
            &[film_scale.as_ref(), film_shift.as_ref()],
            op,
        )?;
        self.check_matching_grad(&x, &grad, dtype, op)?;
        let stats_len = checked_mul_shape(op, stats.shape(), n * num_groups, 3, "stats size overflow")?;
        self.check_f32_stats(&stats, stats_len, op, "stats length mismatch")?;
        let [need_x, need_w, need_b, need_fs, need_fb] = need;
        let has_film = film_scale.is_some() || film_shift.is_some() || need_fs || need_fb;
        if op == "group_norm_film_act_backward" || has_film || act != NormAct::None {
            let slots = if has_film {
                8
            } else if act != NormAct::None {
                7
            } else {
                5
            };
            check_min_storage_buffers(&self.ctx, slots, op)?;
        }
        let _p = profile::scope(|| format!("{op} {n}x{c}x{hw} g={num_groups} {act:?} {dtype:?}"));
        let (len, nc) = (x.layout.numel(), n * c);
        let outs = self.alloc_outs([
            (need_x, dtype, len),
            (need_w, CoreDType::F32, c),
            (need_b, CoreDType::F32, c),
            (need_fs, CoreDType::F32, nc),
            (need_fb, CoreDType::F32, nc),
        ])?;
        if need.iter().any(|&v| v) {
            let (xd, gd, sd, wd, bd) = (
                self.dense(&x)?,
                self.dense(&grad)?,
                self.dense(&stats)?,
                self.dense_opt(&weight)?,
                self.dense_opt(&bias)?,
            );
            let fsd = self.strided_row_opt(&film_scale, n, c, false, false)?;
            let fbd = self.strided_row_opt(&film_shift, n, c, false, false)?;
            group_norm::group_norm_film_act_backward(
                &self.ctx,
                xd.raw(),
                gd.raw(),
                dense_param(&wd, &weight),
                dense_param(&bd, &bias),
                film_buf(&fsd, &film_scale),
                film_buf(&fbd, &film_shift),
                sd.raw(),
                outs[0].raw(),
                outs[1].raw(),
                outs[2].raw(),
                outs[3].raw(),
                outs[4].raw(),
                n,
                c,
                hw,
                num_groups,
                gn_act(act),
                kdt(dtype),
            )
            .core()?;
        }
        Ok(self.wrap_outs(outs))
    }

    pub(super) fn run_softmax_backward(
        &self,
        y: View<'_>,
        grad: View<'_>,
        dim: usize,
        log: bool,
    ) -> Result<Storage> {
        const OP: &str = "softmax_backward";
        let dtype = self.check_float(&y, OP)?;
        check_dtype_eq(OP, dtype, grad.storage.dtype())?;
        check_same_shape(OP, y.shape(), grad.shape())?;
        check_dim_in_range(OP, dim, y.shape().rank())?;
        self.check_fits(&y, OP)?;
        self.check_fits(&grad, OP)?;
        let _p = profile::scope(|| format!("softmax_bwd {:?} dim {dim}", y.shape().dims()));
        self.alloc_wrap_nonempty(dtype, y.layout.numel(), |out| {
            let (yd, gd) = (self.dense(&y)?, self.dense(&grad)?);
            let dims = split3(y.shape().dims(), dim);
            softmax_bwd::softmax_backward_dim(&self.ctx, yd.raw(), gd.raw(), out, dims, log, kdt(dtype))
                .core()
        })
    }

    pub(super) fn run_reduce_var(&self, x: View<'_>, dim: usize, unbiased: bool) -> Result<Storage> {
        const OP: &str = "reduce_var";
        require_f32(&x, OP)?;
        self.check_fits(&x, OP)?;
        check_dim_in_range(OP, dim, x.shape().rank())?;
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
            let xv = norm::BnView { buf: xd.raw(), offset: x_off, n_stride: x_ns };
            norm::batch_norm_forward_strided(&self.ctx, &d, xv, wd.raw(), bd.raw(), eps, run, y, mean, invstd)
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
            let xv = norm::BnView { buf: xd.raw(), offset: x_off, n_stride: x_ns };
            let gv = norm::BnView { buf: gd.raw(), offset: g_off, n_stride: g_ns };
            norm::batch_norm_backward_strided(
                &self.ctx,
                &d,
                xv,
                gv,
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
        let (dtype, (n, c, oh, ow)) = (grad.storage.dtype(), nchw(grad.shape()));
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
