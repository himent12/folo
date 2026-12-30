//! Fused kernels behind optional `Backend` hooks (conv+bias+act, train-mode BatchNorm, optimizer/scaler ops).

use smallvec::SmallVec;

use super::{
    all_unique_cells, cast_conv_wb_f16, check_inplace_grad, check_shape_eq, conv_bias_grad, conv2d_bwd_input,
    conv2d_bwd_weight, dedup_read_guards, opt_unsupported, push_opt, push_unique_cell, unsupported,
    with_views_dyn, with_views_of, with_write_unversioned, with_write_unversioned_opt,
};
use crate::autograd::is_grad_enabled;
use crate::backend::{Conv2dParams, NormReduce, OptimItem, OptimStep, RunningUpdate, UnaryOp, View};
use crate::shared::Shared;
use crate::{DType, Device, Error, Result, Shape, Storage, Tensor};

/// Output and per-channel statistics returned by [`Tensor::batch_norm_act_train`].
#[derive(Debug, Clone)]
pub struct BatchNormTrain {
    /// `act((x - mean) * invstd * weight + bias)`, `[N, C, H, W]`.
    pub y: Tensor,
    /// Batch mean, `[C]`.
    pub mean: Tensor,
    /// `1 / sqrt(biased batch variance + eps)`, `[C]`.
    pub invstd: Tensor,
}

fn conv_records(xs: &[&Tensor], w: &Tensor, bias: Option<&Tensor>) -> bool {
    is_grad_enabled() && xs.iter().copied().chain([w]).chain(bias).any(Tensor::requires_grad)
}

fn check_conv_nograd(x: &Tensor, w: &Tensor, bias: Option<&Tensor>, op: &'static str) -> Result<()> {
    if conv_records(&[x], w, bias) {
        return Err(Error::invalid_arg(op, "not differentiable: call it under no_grad"));
    }
    Ok(())
}

fn conv_uniform(xs: &[&Tensor], w: &Tensor, bias: Option<&Tensor>, op: &'static str) -> bool {
    let Some(&first) = xs.first() else { return false };
    let (dev, dt) = (first.device(), first.dtype());
    xs.iter().copied().chain([w]).chain(bias).all(|t| t.device() == dev && t.dtype() == dt)
        && first.check_float(op).is_ok()
}

fn conv_out_shape_dims(
    (n, c, h, wi): (usize, usize, usize, usize),
    w: &Tensor,
    bias: Option<&Tensor>,
    p: &Conv2dParams,
) -> Option<Shape> {
    let (o, cg, kh, kw) = w.dims4().ok()?;
    let ok = p.groups > 0
        && !p.stride.contains(&0)
        && !p.dilation.contains(&0)
        && cg * p.groups == c
        && o % p.groups == 0
        && kh > 0
        && kw > 0
        && bias.is_none_or(|b| b.dims() == [o]);
    let [oh, ow] = ok.then(|| p.output_hw(h, wi, kh, kw))??;
    [o, oh, ow].iter().try_fold(n, |a, &b| a.checked_mul(b))?;
    Some(Shape::new(&[n, o, oh, ow]))
}

fn can_autocast_conv2d(xs: &[&Tensor], w: &Tensor, bias: Option<&Tensor>) -> bool {
    let Some(&first) = xs.first() else { return false };
    let dev = first.device();
    let all = || xs.iter().copied().chain([w]).chain(bias);
    crate::autocast::autocast_dtype() == Some(DType::F16)
        && !dev.is_cpu()
        && first.backend().is_ok_and(|b| b.computes_f16())
        && all().all(|t| t.device() == dev && t.dtype().is_float())
        && all().any(|t| t.dtype() == DType::F32)
}

fn cast_conv_f16(
    xs: &[&Tensor],
    w: &Tensor,
    bias: Option<&Tensor>,
    op: &'static str,
) -> Result<(SmallVec<[Tensor; 8]>, Tensor, Option<Tensor>)> {
    for t in xs.iter().copied().chain([w]).chain(bias) {
        t.check_float(op)?;
    }
    let (w16, b16) = cast_conv_wb_f16(w, bias)?;
    let xs16 = crate::with_no_grad(|| xs.iter().map(|x| x.to_dtype(DType::F16)).collect::<Result<_>>())?;
    Ok((xs16, w16, b16))
}

fn cat_dims4(xs: &[&Tensor]) -> Option<(usize, usize, usize, usize)> {
    let (n, mut c, h, w) = xs.first()?.dims4().ok()?;
    for &x in &xs[1..] {
        let (n2, c2, h2, w2) = x.dims4().ok()?;
        if (n2, h2, w2) != (n, h, w) {
            return None;
        }
        c = c.checked_add(c2)?;
    }
    Some((n, c, h, w))
}

fn conv_views_opt(
    xs: &[&Tensor],
    w: &Tensor,
    bias: Option<&Tensor>,
    extra: Option<&Tensor>,
    f: impl FnOnce(&[View<'_>], View<'_>, Option<View<'_>>, Option<View<'_>>) -> Result<Storage>,
) -> Result<Option<Storage>> {
    let k = xs.len();
    let mut ts: SmallVec<[&Tensor; 8]> = SmallVec::with_capacity(k + 3);
    ts.extend_from_slice(xs);
    ts.push(w);
    let (ei, bi) = (push_opt(&mut ts, extra), push_opt(&mut ts, bias));
    opt_unsupported(with_views_dyn(&ts, |v| f(&v[..k], v[k], bi.map(|i| v[i]), ei.map(|i| v[i]))))
}

fn check_optim_state_len(op: &'static str, step: &OptimStep, len: usize, k: Option<usize>) -> Result<()> {
    let ok = match step {
        OptimStep::Sgd { .. }
        | OptimStep::SgdDecoupled { .. }
        | OptimStep::SgdCautious { .. }
        | OptimStep::SgdDecoupledCautious { .. } => len <= 1,
        OptimStep::AdamW { .. } => len == 2,
        OptimStep::Axpby { .. } => len == 0,
    };
    if !ok || k.is_some_and(|k| len != k) {
        return Err(Error::invalid_arg(op, format!("{len} state tensors do not fit {step:?}")));
    }
    Ok(())
}

fn optim_item_fits(p: &Tensor, g: &Tensor, state: &[&Tensor], dev: Device) -> bool {
    let fits = |t: &Tensor| t.is_dense_f32(dev) && t.shape() == p.shape();
    g.shape() == p.shape()
        && g.dtype() == DType::F32
        && g.device() == dev
        && fits(p)
        && state.iter().all(|t| fits(t))
}

fn is_u32_flag(f: &Tensor, dev: Device) -> bool {
    f.dtype() == DType::U32
        && f.numel() == 1
        && f.device() == dev
        && f.layout().contiguous_range() == Some(0..1)
}

fn check_bn_params(x: &Tensor, c: usize, params: &[&Tensor], op: &'static str) -> Result<()> {
    for &t in params {
        t.check_f32(op)?;
        x.check_same_device(t, op)?;
        if t.dims() != [c] {
            return Err(Error::ShapeMismatch { op, lhs: x.shape().clone(), rhs: t.shape().clone() });
        }
    }
    Ok(())
}

fn wrap_bn(
    a: Storage,
    b: Storage,
    c: Storage,
    s0: Shape,
    ch: usize,
    op: &'static str,
) -> Result<(Tensor, Tensor, Tensor)> {
    let cs = Shape::new(&[ch]);
    Ok((Tensor::wrap(a, s0, op)?, Tensor::wrap(b, cs.clone(), op)?, Tensor::wrap(c, cs, op)?))
}

#[allow(clippy::too_many_arguments)]
fn conv2d_act_cat_train_try(
    xs: &[&Tensor],
    w_run: &Tensor,
    b_run: Option<&Tensor>,
    weight: &Tensor,
    bias: Option<&Tensor>,
    p: &Conv2dParams,
    act: Option<UnaryOp>,
    autocast: bool,
) -> Result<Option<Tensor>> {
    const OP: &str = "conv2d_act_cat";
    let first = xs[0];
    let Some((n, c_total, h, wi)) = cat_dims4(xs).filter(|d| d.1 > 0) else {
        return Ok(None);
    };
    let Some(out_shape) = conv_out_shape_dims((n, c_total, h, wi), w_run, b_run, p) else {
        return Ok(None);
    };
    let b = first.backend()?;
    let Some(storage) =
        conv_views_opt(xs, w_run, b_run, None, |vs, wv, bv, _| b.conv2d_act_cat(vs, wv, bv, p, act))?
    else {
        return Ok(None);
    };
    let out = Tensor::wrap(storage, out_shape, OP)?;
    let mut inputs: SmallVec<[&Tensor; 10]> = SmallVec::with_capacity(xs.len() + 2);
    inputs.extend_from_slice(xs);
    inputs.push(weight);
    inputs.extend(bias);
    if !Tensor::needs_track(&inputs) {
        return Ok(Some(out));
    }
    let x_reqs: SmallVec<[bool; 8]> = xs.iter().map(|x| x.requires_grad()).collect();
    let x_chs: SmallVec<[usize; 8]> = xs.iter().map(|x| x.dims()[1]).collect();
    let (any_x_req, w_req) = (x_reqs.iter().any(|&r| r), weight.requires_grad());
    let mut saved = SmallVec::new();
    let mut save = |t: &Tensor| {
        let d = t.detach();
        push_unique_cell(&mut saved, &d);
        d
    };
    let y_saved = act.is_some().then(|| save(&out));
    let xs_saved: SmallVec<[Tensor; 8]> =
        if w_req { xs.iter().map(|x| save(x)).collect() } else { SmallVec::new() };
    let w_in = any_x_req.then(|| {
        let d = if autocast { w_run.clone() } else { weight.detach() };
        push_unique_cell(&mut saved, &d);
        if autocast {
            push_unique_cell(&mut saved, weight);
        }
        d
    });
    let (cat_shape, w_shape, w_dtype) =
        (Shape::new(&[n, c_total, h, wi]), weight.shape().clone(), weight.dtype());
    let bias_info = bias.map(|b| (b.requires_grad(), b.dtype()));
    let p = *p;
    Ok(Some(out.track_only_saved(OP, &inputs, saved, move |g| {
        let dz = match act {
            None => g.contiguous()?,
            Some(UnaryOp::Sigmoid) => {
                let y = y_saved.as_ref().unwrap();
                g.mul(&y.rsub_scalar(1.0)?.mul(y)?)?.contiguous()?
            }
            Some(UnaryOp::Tanh) => {
                g.mul(&y_saved.as_ref().unwrap().square()?.rsub_scalar(1.0)?)?.contiguous()?
            }
            _ => unreachable!("unsupported training conv2d_act_cat activation"),
        };
        let mut gs: SmallVec<[Option<Tensor>; 2]> = SmallVec::with_capacity(x_chs.len() + 2);
        if any_x_req {
            let dx = conv2d_bwd_input(&dz, w_in.as_ref().unwrap(), &cat_shape, &p)?;
            let mut off = 0usize;
            for (&c_i, &req) in x_chs.iter().zip(&x_reqs) {
                gs.push(req.then(|| dx.narrow(1, off, c_i)).transpose()?);
                off += c_i;
            }
        } else {
            gs.extend(std::iter::repeat_n(None, x_chs.len()));
        }
        let gw = if w_req {
            if w_shape.numel() == 0 || cat_shape.numel() == 0 || dz.numel() == 0 {
                Some(Tensor::zeros_with(&w_shape, w_dtype, dz.device())?)
            } else {
                let [o, _, kh, kw] = *w_shape.dims() else { unreachable!("conv2d weight is 4-D") };
                let mut parts: SmallVec<[Tensor; 8]> = SmallVec::with_capacity(xs_saved.len());
                for (x_i, &c_i) in xs_saved.iter().zip(&x_chs) {
                    if c_i > 0 {
                        parts.push(conv2d_bwd_weight(
                            x_i,
                            &dz,
                            &Shape::new(&[o, c_i, kh, kw]),
                            &p,
                            w_dtype,
                            autocast,
                        )?);
                    }
                }
                Some(if parts.len() == 1 { parts.pop().unwrap() } else { Tensor::cat(&parts, 1)? })
            }
        } else {
            None
        };
        gs.push(gw);
        if let Some((b_req, bd)) = bias_info {
            gs.push(conv_bias_grad(&dz, w_shape.dims()[0], b_req, bd, autocast)?);
        }
        Ok(gs)
    })))
}

fn conv2d_act_infer_try(
    xs: &[&Tensor],
    weight: &Tensor,
    bias: Option<&Tensor>,
    p: &Conv2dParams,
    act: Option<UnaryOp>,
    op: &'static str,
) -> Result<Option<Tensor>> {
    if !conv_uniform(xs, weight, bias, op) {
        return Ok(None);
    }
    let Some(shape) = cat_dims4(xs).and_then(|d| conv_out_shape_dims(d, weight, bias, p)) else {
        return Ok(None);
    };
    let first = xs[0];
    #[cfg(target_arch = "x86_64")]
    if first.device().is_cpu()
        && act == Some(UnaryOp::Silu)
        && let Some(bias_t) = bias
        && let Some(y) = crate::cpu::try_conv2d_act_cat_polyphase(xs, weight, bias_t, p)?
    {
        return Ok(Some(y));
    }
    let b = first.backend()?;
    conv_views_opt(xs, weight, bias, None, |vs, wv, bv, _| {
        if vs.len() == 1 { b.conv2d_act(vs[0], wv, bv, p, act) } else { b.conv2d_act_cat(vs, wv, bv, p, act) }
    })?
    .map(|s| Tensor::wrap(s, shape, op))
    .transpose()
}

impl Tensor {
    /// Inference-fused `act(conv2d(self, weight) + bias)`; falls back to `conv2d_with` + `unary` when recording or unsupported.
    pub fn conv2d_act(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        p: &Conv2dParams,
        act: Option<UnaryOp>,
    ) -> Result<Tensor> {
        if !conv_records(&[self], weight, bias) {
            if can_autocast_conv2d(&[self], weight, bias) {
                let (xs16, w16, b16) = cast_conv_f16(&[self], weight, bias, "conv2d_act")?;
                return xs16[0].conv2d_act(&w16, b16.as_ref(), p, act);
            }
            if let Some(y) = conv2d_act_infer_try(&[self], weight, bias, p, act, "conv2d_act")? {
                return Ok(y);
            }
        }
        let y = self.conv2d_with(weight, bias, p)?;
        if let Some(op) = act { y.unary(op) } else { Ok(y) }
    }

    /// [`Tensor::conv2d_act`] over `Tensor::cat(xs, 1)` without materialising the concatenation when supported.
    ///
    /// Supports both inference and autograd training on GPU (`act` in `{None, Sigmoid, Tanh}` fused directly;
    /// other activations run fused linear `conv2d_act_cat(..., None)` followed by `unary`), computing exact
    /// per-branch input and weight gradients without ever materialising `Tensor::cat(xs, 1)`.
    pub fn conv2d_act_cat(
        xs: &[&Tensor],
        weight: &Tensor,
        bias: Option<&Tensor>,
        p: &Conv2dParams,
        act: Option<UnaryOp>,
    ) -> Result<Tensor> {
        let first = *xs.first().ok_or_else(|| Error::invalid_arg("conv2d_act_cat", "no inputs given"))?;
        if xs.len() == 1 {
            return first.conv2d_act(weight, bias, p, act);
        }
        if conv_records(xs, weight, bias) {
            if !first.device().is_cpu() {
                if p.groups == 1 && act.is_some_and(|op| !matches!(op, UnaryOp::Sigmoid | UnaryOp::Tanh)) {
                    return Self::conv2d_act_cat(xs, weight, bias, p, None)?.unary(act.unwrap());
                }
                if can_autocast_conv2d(xs, weight, bias) {
                    let xs16: SmallVec<[Tensor; 8]> =
                        xs.iter().map(|x| x.to_dtype(DType::F16)).collect::<Result<_>>()?;
                    let refs: SmallVec<[&Tensor; 8]> = xs16.iter().collect();
                    if p.groups == 1 {
                        let (w16, b16) = cast_conv_wb_f16(weight, bias)?;
                        if let Some(out) =
                            conv2d_act_cat_train_try(&refs, &w16, b16.as_ref(), weight, bias, p, act, true)?
                        {
                            return Ok(out);
                        }
                    }
                    let b_fb = if !crate::autocast::casts(weight) && bias.is_some_and(crate::autocast::casts)
                    {
                        bias.map(|b| b.to_dtype(DType::F16)).transpose()?
                    } else {
                        bias.cloned()
                    };
                    return Tensor::cat(&refs, 1)?.conv2d_act(weight, b_fb.as_ref(), p, act);
                } else if p.groups == 1
                    && conv_uniform(xs, weight, bias, "conv2d_act_cat")
                    && let Some(out) =
                        conv2d_act_cat_train_try(xs, weight, bias, weight, bias, p, act, false)?
                {
                    return Ok(out);
                }
            }
            return Tensor::cat(xs, 1)?.conv2d_act(weight, bias, p, act);
        }
        if can_autocast_conv2d(xs, weight, bias) {
            let (xs16, w16, b16) = cast_conv_f16(xs, weight, bias, "conv2d_act_cat")?;
            let refs: SmallVec<[&Tensor; 8]> = xs16.iter().collect();
            return Self::conv2d_act_cat(&refs, &w16, b16.as_ref(), p, act);
        }
        if let Some(y) = conv2d_act_infer_try(xs, weight, bias, p, act, "conv2d_act_cat")? {
            return Ok(y);
        }
        Tensor::cat(xs, 1)?.conv2d_act(weight, bias, p, act)
    }

    /// Sparse [`Tensor::conv2d_act`] computing only output sites `at` (`U32 [S]`, strict receptive-field isolation).
    pub fn conv2d_act_at(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        p: &Conv2dParams,
        act: Option<UnaryOp>,
        at: &Tensor,
    ) -> Result<Tensor> {
        self.conv2d_act_at_impl(weight, bias, p, act, at, false)
    }

    /// Tile-patched [`Tensor::conv2d_act_at`] permitting tiled algorithms (e.g. Winograd F(4x4)) for bit-exact parity.
    pub fn conv2d_act_at_tiles(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        p: &Conv2dParams,
        act: Option<UnaryOp>,
        at: &Tensor,
    ) -> Result<Tensor> {
        self.conv2d_act_at_impl(weight, bias, p, act, at, true)
    }

    fn conv2d_act_at_impl(
        &self,
        w: &Tensor,
        bias: Option<&Tensor>,
        p: &Conv2dParams,
        act: Option<UnaryOp>,
        at: &Tensor,
        tiled: bool,
    ) -> Result<Tensor> {
        let op = if tiled { "conv2d_act_at_tiles" } else { "conv2d_act_at" };
        check_conv_nograd(self, w, bias, op)?;
        if at.rank() != 1 || at.dtype() != DType::U32 {
            return Err(Error::invalid_shape(op, at.shape(), "sites must be a U32 vector"));
        }
        self.check_same_device(at, op)?;
        if conv_uniform(&[self], w, bias, op)
            && let Some(shape) = self.dims4().ok().and_then(|d| conv_out_shape_dims(d, w, bias, p))
        {
            let b = self.backend()?;
            let res = conv_views_opt(&[self], w, bias, Some(at), |xs, wv, bv, av| {
                let av = av.unwrap();
                if tiled {
                    b.conv2d_act_at_tiles(xs[0], wv, bv, p, act, av)
                } else {
                    b.conv2d_act_at(xs[0], wv, bv, p, act, av)
                }
            })?;
            if let Some(s) = res {
                return Tensor::wrap(s, shape, op);
            }
        }
        self.conv2d_act(w, bias, p, act)
    }

    /// Sparse [`Tensor::conv2d_act`] at per-image pixel list `sites` (`U32 [N, 1 + cap]`); `Ok(None)` if unsupported.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_act_sites(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        p: &Conv2dParams,
        act: Option<UnaryOp>,
        sites: &Tensor,
        to_map: bool,
    ) -> Result<Option<Tensor>> {
        const OP: &str = "conv2d_act_sites";
        check_conv_nograd(self, weight, bias, OP)?;
        let n = self.dims().first().copied().unwrap_or(0);
        let [sn, w] = *sites.dims() else {
            return Err(Error::invalid_shape(OP, sites.shape(), "sites must be [N, 1 + cap]"));
        };
        if sites.dtype() != DType::U32 || sn != n || w == 0 {
            return Err(Error::invalid_shape(OP, sites.shape(), "sites must be U32 [N, 1 + cap]"));
        }
        self.check_same_device(sites, OP)?;
        let Some(shape) = self
            .dims4()
            .ok()
            .and_then(|d| conv_out_shape_dims(d, weight, bias, p))
            .filter(|_| conv_uniform(&[self], weight, bias, OP))
        else {
            return Ok(None);
        };
        let shape = if to_map { shape } else { Shape::new(&[n, shape.dims()[1], w - 1]) };
        let b = self.backend()?;
        let s = conv_views_opt(&[self], weight, bias, Some(sites), |xs, wv, bv, sv| {
            b.conv2d_act_sites(xs[0], wv, bv, p, act, sv.unwrap(), to_map)
        })?;
        s.map(|s| Tensor::wrap(s, shape, OP)).transpose()
    }

    /// Fused train-mode BatchNorm + optional activation (not recorded by autograd); `Ok(None)` if unsupported.
    pub fn batch_norm_act_train(
        &self,
        weight: &Tensor,
        bias: &Tensor,
        eps: f64,
        act: Option<UnaryOp>,
        running: Option<(&Tensor, &Tensor, f64)>,
    ) -> Result<Option<BatchNormTrain>> {
        const OP: &str = "batch_norm_act_train";
        let (n, c, h, w) = self.check_nchw(OP)?;
        if n * h * w == 0 {
            return Err(Error::invalid_shape(OP, self.shape(), "needs at least one value per channel"));
        }
        self.check_float(OP)?;
        let mut params: SmallVec<[&Tensor; 4]> = smallvec::smallvec![weight, bias];
        if let Some((rm, rv, _)) = running {
            params.extend([rm, rv]);
        }
        check_bn_params(self, c, &params, OP)?;
        let b = self.backend()?;
        let r = with_views_of([self, weight, bias], |v| {
            let Some((rm, rv, mom)) = running else {
                return b.batch_norm_act(v[0], v[1], v[2], eps as f32, act, None);
            };
            for t in [rm, rv] {
                if t.layout().contiguous_range() != Some(0..c) {
                    return Err(Error::invalid_shape(OP, t.shape(), "running statistics must be contiguous"));
                }
                if [self, weight, bias].iter().any(|o| o.same_storage(t)) {
                    return Err(Error::invalid_arg(OP, "running statistics share storage with an input"));
                }
            }
            if rm.same_storage(rv) {
                return Err(Error::invalid_arg(OP, "running mean and variance share a storage"));
            }
            let (mut gm, mut gv) = (rm.cell().write_unversioned(), rv.cell().write_unversioned());
            let upd = RunningUpdate { mean: &mut gm, var: &mut gv, momentum: mom as f32 };
            let r = b.batch_norm_act(v[0], v[1], v[2], eps as f32, act, Some(upd));
            if !matches!(&r, Err(e) if unsupported(e)) {
                rm.cell().mark_modified();
                rv.cell().mark_modified();
            }
            r
        });
        let Some((y, mean, invstd)) = opt_unsupported(r)? else { return Ok(None) };
        let (y, mean, invstd) = wrap_bn(y, mean, invstd, self.shape().clone(), c, OP)?;
        Ok(Some(BatchNormTrain { y, mean, invstd }))
    }

    /// Backward of [`Tensor::batch_norm_act_train`]: `(dx, dweight, dbias)`, or `Ok(None)` if unsupported.
    #[allow(clippy::too_many_arguments)]
    pub fn batch_norm_act_train_backward(
        &self,
        grad: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        mean: &Tensor,
        invstd: &Tensor,
        act: Option<UnaryOp>,
    ) -> Result<Option<(Tensor, Tensor, Tensor)>> {
        const OP: &str = "batch_norm_act_train_backward";
        let (_, c, _, _) = self.check_nchw(OP)?;
        check_shape_eq(OP, self.shape(), grad.shape())?;
        self.check_float(OP)?;
        grad.check_float_like(self, OP)?;
        self.check_same_device(grad, OP)?;
        check_bn_params(self, c, &[weight, bias, mean, invstd], OP)?;
        let b = self.backend()?;
        let r = with_views_of([self, grad, weight, bias, mean, invstd], |v| {
            b.batch_norm_act_backward(v[0], v[1], v[2], v[3], v[4], v[5], act)
        });
        let Some((dx, dw, db)) = opt_unsupported(r)? else { return Ok(None) };
        Ok(Some(wrap_bn(dx, dw, db, self.shape().clone(), c, OP)?))
    }

    /// Fused in-place optimizer update; returns `Ok(false)` (touching nothing) if unsupported or ineligible.
    pub fn optimizer_step_(&self, grad: &Tensor, state: &[&Tensor], step: &OptimStep) -> Result<bool> {
        const OP: &str = "optimizer_step_";
        check_inplace_grad(OP, std::iter::once(self).chain(state.iter().copied()))?;
        check_optim_state_len(OP, step, state.len(), None)?;
        if !optim_item_fits(self, grad, state, self.device())
            || !all_unique_cells([self, grad].into_iter().chain(state.iter().copied()))
        {
            return Ok(false);
        }
        let (b, gr) = (self.backend()?, grad.cell().read());
        let mut targets: SmallVec<[&Tensor; 3]> = smallvec::smallvec![self];
        targets.extend_from_slice(state);
        with_write_unversioned(&targets, |ms| {
            let (p, st) = ms.split_first_mut().unwrap();
            b.optimizer_step(p, View::new(&gr, grad.layout()), st, step)
        })
    }

    /// Fused in-place `self *= factor` setting `U32` `flag` nonzero on non-finite; `Ok(false)` if unsupported.
    pub fn unscale_check_(&self, factor: f32, flag: &Tensor) -> Result<bool> {
        check_inplace_grad("unscale_check_", [self, flag])?;
        if !self.is_dense_f32(self.device()) || !is_u32_flag(flag, self.device()) || self.same_storage(flag) {
            return Ok(false);
        }
        let b = self.backend()?;
        with_write_unversioned(&[self, flag], |ms| {
            let [x, f] = ms else { unreachable!() };
            b.unscale_check(x, self.numel(), factor, f)
        })
    }

    /// Multi-tensor [`Tensor::optimizer_step_`]; returns `Ok(false)` if unsupported or any tensor is ineligible.
    pub fn optimizer_step_many_(
        params: &[&Tensor],
        grads: &[&Tensor],
        states: &[Vec<&Tensor>],
        step: &OptimStep,
    ) -> Result<bool> {
        const OP: &str = "optimizer_step_many_";
        if params.len() != grads.len() || params.len() != states.len() {
            return Err(Error::invalid_arg(
                OP,
                format!("{} parameters, {} gradients, {} states", params.len(), grads.len(), states.len()),
            ));
        }
        let Some(&first) = params.first() else { return Ok(true) };
        let (k, dev) = (states[0].len(), first.device());
        let targets: Vec<&Tensor> = params.iter().copied().chain(states.iter().flatten().copied()).collect();
        check_inplace_grad(OP, targets.iter().copied())?;
        for s in states {
            check_optim_state_len(OP, step, s.len(), Some(k))?;
        }
        if !params.iter().zip(grads).zip(states).all(|((p, g), s)| optim_item_fits(p, g, s, dev)) {
            return Ok(false);
        }
        let mut seen = std::collections::HashSet::with_capacity(targets.len());
        if !targets.iter().all(|t| seen.insert(Shared::as_ptr(t.cell())))
            || grads.iter().any(|g| seen.contains(&Shared::as_ptr(g.cell())))
        {
            return Ok(false);
        }
        let (b, (gr, gi)) = (first.backend()?, dedup_read_guards(grads.iter().copied()));
        with_write_unversioned(&targets, |ms| {
            let (ps, ss) = ms.split_at_mut(params.len());
            let mut chunks = (k > 0).then(|| ss.chunks_mut(k));
            let mut items: Vec<OptimItem<'_>> = ps
                .iter_mut()
                .zip(&gi)
                .zip(grads)
                .map(|((p, &idx), g)| OptimItem {
                    param: p,
                    grad: View::new(&gr[idx], g.layout()),
                    state: chunks.as_mut().map_or_else(Vec::new, |it| {
                        it.next().unwrap().iter_mut().map(|s| &mut **s).collect()
                    }),
                })
                .collect();
            b.optimizer_step_many(&mut items, step)
        })
    }

    /// Multi-tensor [`Tensor::optimizer_step_`] with per-parameter [`OptimStep`] coefficients (packing
    /// heterogeneous LLRD parameter groups into shared dispatches); returns `Ok(false)` if unsupported or ineligible.
    pub fn optimizer_step_many_hetero_(
        params: &[&Tensor],
        grads: &[&Tensor],
        states: &[&[&Tensor]],
        steps: &[OptimStep],
    ) -> Result<bool> {
        const OP: &str = "optimizer_step_many_hetero_";
        if params.len() != grads.len() || params.len() != states.len() || params.len() != steps.len() {
            return Err(Error::invalid_arg(
                OP,
                format!(
                    "{} parameters, {} gradients, {} states, {} steps",
                    params.len(),
                    grads.len(),
                    states.len(),
                    steps.len()
                ),
            ));
        }
        let Some(&first) = params.first() else { return Ok(true) };
        let dev = first.device();
        let total_targets = params.len() + states.iter().map(|s| s.len()).sum::<usize>();
        let mut targets: Vec<&Tensor> = Vec::with_capacity(total_targets);
        targets.extend_from_slice(params);
        for s in states {
            targets.extend_from_slice(s);
        }
        check_inplace_grad(OP, targets.iter().copied())?;
        for (s, step) in states.iter().zip(steps) {
            check_optim_state_len(OP, step, s.len(), None)?;
        }
        if !params.iter().zip(grads).zip(states).all(|((p, g), s)| optim_item_fits(p, g, s, dev)) {
            return Ok(false);
        }
        let mut seen = std::collections::HashSet::with_capacity(targets.len());
        if !targets.iter().all(|t| seen.insert(Shared::as_ptr(t.cell())))
            || grads.iter().any(|g| seen.contains(&Shared::as_ptr(g.cell())))
        {
            return Ok(false);
        }
        let (b, (gr, gi)) = (first.backend()?, dedup_read_guards(grads.iter().copied()));
        with_write_unversioned(&targets, |ms| {
            let (ps, mut ss) = ms.split_at_mut(params.len());
            let mut items: Vec<OptimItem<'_>> = Vec::with_capacity(params.len());
            for (((p, &idx), g), st_ref) in ps.iter_mut().zip(&gi).zip(grads).zip(states) {
                let (head, tail) = ss.split_at_mut(st_ref.len());
                ss = tail;
                items.push(OptimItem {
                    param: p,
                    grad: View::new(&gr[idx], g.layout()),
                    state: head.iter_mut().map(|s| &mut **s).collect(),
                });
            }
            b.optimizer_step_many_hetero(&mut items, steps)
        })
    }

    /// Single-pass fused unscale (`x *= factor` when `factor != 1.0`) + scaled L2-norm + clip factors
    /// `(finite_scalar, f1, f2)` (each `[1]` `F32`); `Ok(None)` if unsupported or ineligible.
    pub fn unscale_norm_clip_prepare_(
        xs: &[&Tensor],
        factor: f32,
        max_norm: f32,
    ) -> Result<Option<(Tensor, Tensor, Tensor)>> {
        const OP: &str = "unscale_norm_clip_prepare_";
        check_inplace_grad(OP, xs.iter().copied())?;
        let Some(&first) = xs.first() else { return Ok(None) };
        let dev = first.device();
        if !xs.iter().all(|t| t.is_dense_f32(dev)) || !all_unique_cells(xs.iter().copied()) {
            return Ok(None);
        }
        let (b, ns) = (first.backend()?, xs.iter().map(|t| t.numel()).collect::<Vec<_>>());
        let Some((fin, f1, f2)) =
            with_write_unversioned_opt(xs, |xm| b.unscale_norm_clip_prepare(xm, &ns, factor, max_norm))?
        else {
            return Ok(None);
        };
        let s1 = Shape::new(&[1]);
        Ok(Some((
            Tensor::wrap(fin, s1.clone(), OP)?,
            Tensor::wrap(f1, s1.clone(), OP)?,
            Tensor::wrap(f2, s1, OP)?,
        )))
    }

    /// Single-pass read-only scaled L2-norm returning `[2]` `F32` `(scale, sum_sq)`; `Ok(None)` if unsupported or ineligible.
    pub fn scaled_norm_many(xs: &[&Tensor]) -> Result<Option<Tensor>> {
        let Some(&first) = xs.first() else { return Ok(None) };
        let dev = first.device();
        if !xs.iter().all(|t| t.is_dense_f32(dev)) {
            return Ok(None);
        }
        let (b, (guards, idx)) = (first.backend()?, dedup_read_guards(xs.iter().copied()));
        let views: Vec<View<'_>> =
            idx.iter().zip(xs).map(|(&i, t)| View::new(&guards[i], t.layout())).collect();
        let s = opt_unsupported(b.scaled_norm_many(&views))?;
        s.map(|s| Tensor::wrap(s, Shape::new(&[2]), "scaled_norm_many")).transpose()
    }

    /// Multi-tensor [`Tensor::unscale_check_`] into one `flag`; returns `Ok(false)` if unsupported or ineligible.
    pub fn unscale_check_many_(xs: &[&Tensor], factor: f32, flag: &Tensor) -> Result<bool> {
        check_inplace_grad("unscale_check_many_", xs.iter().copied().chain([flag]))?;
        let dev = flag.device();
        if !is_u32_flag(flag, dev)
            || !xs.iter().all(|t| t.is_dense_f32(dev))
            || !all_unique_cells(xs.iter().copied().chain([flag]))
        {
            return Ok(false);
        }
        if xs.is_empty() {
            return Ok(true);
        }
        let (b, ns) = (flag.backend()?, xs.iter().map(|t| t.numel()).collect::<Vec<_>>());
        let targets: Vec<&Tensor> = xs.iter().copied().chain([flag]).collect();
        with_write_unversioned(&targets, |ms| {
            let (f, xm) = ms.split_last_mut().unwrap();
            b.unscale_check_many(xm, &ns, factor, f)
        })
    }

    /// Global-norm partial reductions (1 per 256 elements) across `xs`; `Ok(None)` if unsupported or ineligible.
    pub fn norm_partials_many(xs: &[&Tensor], op: NormReduce, h: Option<&Tensor>) -> Result<Option<Tensor>> {
        let Some(&first) = xs.first() else { return Ok(None) };
        let dev = first.device();
        if !xs.iter().all(|t| t.is_dense_f32(dev)) || !h.is_none_or(|h| h.is_dense_f32(dev) && h.numel() == 1)
        {
            return Ok(None);
        }
        let (b, guards, hg) = (
            first.backend()?,
            xs.iter().map(|t| t.cell().read()).collect::<Vec<_>>(),
            h.map(|h| h.cell().read()),
        );
        let views: Vec<View<'_>> = guards.iter().zip(xs).map(|(g, t)| View::new(g, t.layout())).collect();
        let hv = hg.as_ref().zip(h).map(|(g, t)| View::new(g, t.layout()));
        let n = xs.iter().map(|t| t.numel().div_ceil(256)).sum();
        let s = opt_unsupported(b.norm_partials_many(&views, op, hv))?;
        s.map(|s| Tensor::wrap(s, Shape::new(&[n]), "norm_partials_many")).transpose()
    }

    /// Multi-tensor in-place `x = (x * f1) * f2` with 1-element `F32` factors; `Ok(false)` if unsupported or ineligible.
    pub fn scale_many_(xs: &[&Tensor], f1: &Tensor, f2: &Tensor) -> Result<bool> {
        check_inplace_grad("scale_many_", xs.iter().copied())?;
        let dev = f1.device();
        if !xs.iter().all(|t| t.is_dense_f32(dev))
            || ![f1, f2].iter().all(|f| f.is_dense_f32(dev) && f.numel() == 1)
            || !all_unique_cells(xs.iter().copied().chain([f1, f2]))
        {
            return Ok(false);
        }
        if xs.is_empty() {
            return Ok(true);
        }
        let (b, (g1, g2), ns) = (
            f1.backend()?,
            (f1.cell().read(), f2.cell().read()),
            xs.iter().map(|t| t.numel()).collect::<Vec<_>>(),
        );
        with_write_unversioned(xs, |xm| {
            b.scale_many(xm, &ns, View::new(&g1, f1.layout()), View::new(&g2, f2.layout()))
        })
    }
}
