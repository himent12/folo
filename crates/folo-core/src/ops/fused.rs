//! Fused kernels behind optional `Backend` hooks (conv+bias+act, train-mode BatchNorm, optimizer/scaler ops).

use std::sync::Arc;

use smallvec::SmallVec;

use super::rope::{
    QkvCfg, qkv_qk_norm_rope2d_bwd_raw, qkv_qk_norm_rope2d_raw, qkv_rope2d_table_grads, to_f32_detached,
    validate_qkv_cfg,
};
use super::{
    all_unique_cells, check_inplace_grad, check_shape_eq, dedup_read_guards, opt_unsupported, unsupported,
    with_views_dyn, with_views_of, with_write_unversioned,
};
use crate::autograd::is_grad_enabled;
use crate::backend::{
    Conv2dParams, FlashAttnParams, NormReduce, OptimItem, OptimStep, RunningUpdate, UnaryOp, View,
};
use crate::{CpuStorage, DType, Device, Error, Result, Shape, Storage, Tensor, no_grad};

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
    let _g = no_grad();
    Ok((
        xs.iter().map(|x| x.to_dtype(DType::F16)).collect::<Result<_>>()?,
        w.to_f16_cached()?,
        bias.map(Tensor::to_f16_cached).transpose()?,
    ))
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
    let ei = extra.map(|e| {
        ts.push(e);
        ts.len() - 1
    });
    let bi = bias.map(|b| {
        ts.push(b);
        ts.len() - 1
    });
    opt_unsupported(with_views_dyn(&ts, |v| f(&v[..k], v[k], bi.map(|i| v[i]), ei.map(|i| v[i]))))
}

fn check_optim_state_len(op: &'static str, step: &OptimStep, len: usize, k: Option<usize>) -> Result<()> {
    let ok = match step {
        OptimStep::Sgd { .. } | OptimStep::SgdDecoupled { .. } => len <= 1,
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

impl Tensor {
    /// Inference-fused `act(conv2d(self, weight) + bias)`; falls back to `conv2d_with` + `unary` when recording or unsupported.
    pub fn conv2d_act(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        p: &Conv2dParams,
        act: Option<UnaryOp>,
    ) -> Result<Tensor> {
        let rec = conv_records(&[self], weight, bias);
        if !rec && can_autocast_conv2d(&[self], weight, bias) {
            let (xs16, w16, b16) = cast_conv_f16(&[self], weight, bias, "conv2d_act")?;
            return xs16[0].conv2d_act(&w16, b16.as_ref(), p, act);
        }
        if !rec
            && conv_uniform(&[self], weight, bias, "conv2d_act")
            && let Some(shape) = self.dims4().ok().and_then(|d| conv_out_shape_dims(d, weight, bias, p))
        {
            let b = self.backend()?;
            if let Some(s) = conv_views_opt(&[self], weight, bias, None, |xs, wv, bv, _| {
                b.conv2d_act(xs[0], wv, bv, p, act)
            })? {
                return Tensor::wrap(s, shape, "conv2d_act");
            }
        }
        let y = self.conv2d_with(weight, bias, p)?;
        if let Some(op) = act { y.unary(op) } else { Ok(y) }
    }

    /// [`Tensor::conv2d_act`] over `Tensor::cat(xs, 1)` without materialising the concatenation when supported.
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
        let rec = conv_records(xs, weight, bias);
        if !rec && can_autocast_conv2d(xs, weight, bias) {
            let (xs16, w16, b16) = cast_conv_f16(xs, weight, bias, "conv2d_act_cat")?;
            let refs: SmallVec<[&Tensor; 8]> = xs16.iter().collect();
            return Self::conv2d_act_cat(&refs, &w16, b16.as_ref(), p, act);
        }
        let cat_dims = first.dims4().ok().and_then(|(n, mut c, h, w)| {
            for &x in &xs[1..] {
                let (n2, c2, h2, w2) = x.dims4().ok()?;
                if (n2, h2, w2) != (n, h, w) {
                    return None;
                }
                c = c.checked_add(c2)?;
            }
            Some((n, c, h, w))
        });
        if !rec
            && conv_uniform(xs, weight, bias, "conv2d_act_cat")
            && let Some(shape) = cat_dims.and_then(|d| conv_out_shape_dims(d, weight, bias, p))
        {
            let b = first.backend()?;
            if let Some(s) =
                conv_views_opt(xs, weight, bias, None, |vs, wv, bv, _| b.conv2d_act_cat(vs, wv, bv, p, act))?
            {
                return Tensor::wrap(s, shape, "conv2d_act_cat");
            }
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
        if !targets.iter().all(|t| seen.insert(Arc::as_ptr(t.cell())))
            || grads.iter().any(|g| seen.contains(&Arc::as_ptr(g.cell())))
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

    /// Fused online-softmax FlashAttention over `[B, H, N_q, hd]` `q` and `[B, H, N_kv, hd]` `k`, `v`.
    pub fn flash_attn(q: &Tensor, k: &Tensor, v: &Tensor, scale: f32, causal: bool) -> Result<Tensor> {
        Self::flash_attn_with(q, k, v, scale, causal, 0, false)
    }

    /// [`Tensor::flash_attn`] with explicit KV-cache `past_len` and `out_bnhd` (`[B, N_q, H, hd]`) layout.
    pub fn flash_attn_with(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f32,
        causal: bool,
        past_len: usize,
        out_bnhd: bool,
    ) -> Result<Tensor> {
        const OP: &str = "flash_attn";
        let track = Tensor::needs_track(&[q, k, v]);
        let p = FlashAttnParams { scale, causal, past_len, out_bnhd, save_lse: track };
        validate_flash_attn([q, k, v], p, OP)?;
        let (out, lse) = flash_attn_raw([q, k, v], p)?;
        if !track {
            return Ok(out);
        }
        let lse_t = lse.expect("flash_attn lse");
        let saved: SmallVec<[_; 1]> = smallvec::smallvec![out.saved_cell(), lse_t.saved_cell()];
        let (qd, kd, vd, od) = (q.detach(), k.detach(), v.detach(), out.detach());
        let need = [q.requires_grad(), k.requires_grad(), v.requires_grad()];
        Ok(out.track_saved_cells(OP, &[q, k, v], saved, move |g| {
            let [dq, dk, dv] = flash_attn_bwd_raw([&qd, &kd, &vd, &od, g, &lse_t], p, need)?;
            Ok(smallvec::smallvec![dq, dk, dv])
        }))
    }

    /// Fused QKV split + optional QK-RMSNorm + optional 2-D RoPE + FlashAttention in 2 GPU dispatches.
    #[allow(clippy::too_many_arguments)]
    pub fn fused_qkv_flash_attn(
        &self,
        num_heads: usize,
        qk_norm: bool,
        w_q: Option<&Tensor>,
        w_k: Option<&Tensor>,
        eps_q: f32,
        eps_k: f32,
        rope2d: Option<(&Tensor, &Tensor, &Tensor, &Tensor, usize, usize)>,
        scale: f32,
        causal: bool,
        out_bnhd: bool,
    ) -> Result<Tensor> {
        const OP: &str = "fused_qkv_flash_attn";
        if !scale.is_finite() {
            return Err(Error::invalid_arg(OP, format!("scale must be finite (got {scale})")));
        }
        let cfg = validate_qkv_cfg(self, num_heads, qk_norm, w_q, w_k, eps_q, eps_k, rope2d, OP)?;
        let mut ins: SmallVec<[&Tensor; 7]> = smallvec::smallvec![self];
        ins.extend([w_q, w_k].into_iter().flatten());
        if let Some((ch, sh, cw, sw, _, _)) = rope2d {
            ins.extend([ch, sh, cw, sw]);
        }
        let track = Tensor::needs_track(&ins);
        let (q, k, v, rstd_qk) = qkv_qk_norm_rope2d_raw(self, &cfg, qk_norm && track)?;
        let fp = FlashAttnParams { scale, causal, past_len: 0, out_bnhd, save_lse: track };
        let (o4, lse) = flash_attn_raw([&q, &k, &v], fp)?;
        let out = if out_bnhd { o4.reshape([cfg.b, cfg.n, cfg.h * cfg.hd])? } else { o4.clone() };
        if !track {
            return Ok(out);
        }
        let (b, n, h, hd) = (cfg.b, cfg.n, cfg.h, cfg.hd);
        let lse_t = lse.expect("flash_attn lse");
        let mut saved: SmallVec<[_; 1]> = smallvec::smallvec![
            q.saved_cell(),
            k.saved_cell(),
            v.saved_cell(),
            o4.saved_cell(),
            lse_t.saved_cell()
        ];
        saved.extend(rstd_qk.as_ref().map(Tensor::saved_cell));
        let ((qkv_d, qkv_req), (wq_d, wq_req), (wk_d, wk_req)) = (
            (self.detach(), self.requires_grad()),
            (w_q.map(Tensor::detach), w_q.is_some_and(Tensor::requires_grad)),
            (w_k.map(Tensor::detach), w_k.is_some_and(Tensor::requires_grad)),
        );
        let rope_det =
            rope2d.map(|(a, b, c, d, gh, gw)| (a.detach(), b.detach(), c.detach(), d.detach(), gh, gw));
        let rope_req = rope2d.map_or([false; 4], |(a, b, c, d, _, _)| {
            [a.requires_grad(), b.requires_grad(), c.requires_grad(), d.requires_grad()]
        });
        let rope_dts =
            rope2d.map_or([DType::F32; 4], |(a, b, c, d, _, _)| [a.dtype(), b.dtype(), c.dtype(), d.dtype()]);
        Ok(out.track_saved_cells(OP, &ins, saved, move |g| {
            let g4 = if out_bnhd { g.reshape([b, n, h, hd])? } else { g.clone() };
            let any_rope = rope_req.iter().any(|&r| r);
            let need_qkv = [qkv_req || wq_req || any_rope, qkv_req || wk_req || any_rope, qkv_req];
            let [dq, dk, dv] = flash_attn_bwd_raw([&q, &k, &v, &o4, &g4, &lse_t], fp, need_qkv)?;
            let r_ref = rope_det.as_ref().map(|(a, b, c, d, gh, gw)| (a, b, c, d, *gh, *gw));
            let c_bw = QkvCfg {
                b,
                n,
                h,
                hd,
                qk_norm,
                w_q: wq_d.as_ref(),
                w_k: wk_d.as_ref(),
                eps_q,
                eps_k,
                rope2d: r_ref,
            };
            let (dqkv, dwq, dwk) = qkv_qk_norm_rope2d_bwd_raw(
                &qkv_d,
                &c_bw,
                [dq.as_ref(), dk.as_ref(), dv.as_ref()],
                rstd_qk.as_ref(),
                [qkv_req, wq_req, wk_req],
            )?;
            let mut gs: SmallVec<[Option<Tensor>; 2]> = smallvec::smallvec![dqkv];
            if wq_d.is_some() {
                gs.push(dwq);
            }
            if wk_d.is_some() {
                gs.push(dwk);
            }
            if rope_det.is_some() {
                if any_rope {
                    gs.extend(qkv_rope2d_table_grads(
                        &qkv_d,
                        &c_bw,
                        dq.as_ref(),
                        dk.as_ref(),
                        rstd_qk.as_ref(),
                        rope_req,
                        rope_dts,
                    )?);
                } else {
                    gs.extend([const { None }; 4]);
                }
            }
            Ok(gs)
        }))
    }
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn axpy_f32(dst: &mut [f32], src: &[f32], s: f32) {
    for (d, &x) in dst.iter_mut().zip(src) {
        *d += s * x;
    }
}

fn cast_dev_opt(t: Option<Tensor>, dev: Device, dt: DType) -> Result<Option<Tensor>> {
    t.map(|x| {
        let x = if x.device() == dev { x } else { x.to_device(dev)? };
        if x.dtype() == dt { Ok(x) } else { x.to_dtype(dt) }
    })
    .transpose()
}

fn cast_dev3(gs: [Option<Tensor>; 3], dev: Device, dt: DType) -> Result<[Option<Tensor>; 3]> {
    let [a, b, c] = gs;
    Ok([cast_dev_opt(a, dev, dt)?, cast_dev_opt(b, dev, dt)?, cast_dev_opt(c, dev, dt)?])
}

fn validate_flash_attn([q, k, v]: [&Tensor; 3], p: FlashAttnParams, op: &'static str) -> Result<()> {
    q.check_same_device_all(&[k, v], op)?;
    if !q.dtype().is_float() {
        return Err(Error::DTypeMismatch { op, expected: DType::F32, got: q.dtype() });
    }
    k.check_float_like(q, op)?;
    v.check_float_like(q, op)?;
    if !p.scale.is_finite() {
        return Err(Error::invalid_arg(op, format!("scale must be finite (got {})", p.scale)));
    }
    let (b, h, nq, hd) =
        q.dims4().map_err(|_| Error::invalid_shape(op, q.shape(), "expected [B, H, N_q, D]"))?;
    let (bk, hk, nkv, hdk) =
        k.dims4().map_err(|_| Error::invalid_shape(op, k.shape(), "expected [B, H, N_kv, D]"))?;
    if (bk, hk, hdk) != (b, h, hd) {
        return Err(Error::ShapeMismatch { op, lhs: Shape::new(&[b, h, nkv, hd]), rhs: k.shape().clone() });
    }
    if v.dims() != [b, h, nkv, hd] {
        return Err(Error::ShapeMismatch { op, lhs: k.shape().clone(), rhs: v.shape().clone() });
    }
    if p.causal && p.past_len.checked_add(nq).is_none() {
        return Err(Error::invalid_arg(op, "past_len + n_q overflow"));
    }
    Ok(())
}

fn flash_attn_cpu_f32([q, k, v]: [&Tensor; 3], p: FlashAttnParams) -> Result<(Tensor, Option<Tensor>)> {
    let ((b, h, nq, hd), (_, _, nkv, _)) = (q.dims4()?, k.dims4()?);
    let (qv, kv, vv) = (q.to_vec::<f32>()?, k.to_vec::<f32>()?, v.to_vec::<f32>()?);
    let (mut out, mut sc) = (vec![0.0f32; b * h * nq * hd], vec![0.0f32; nkv]);
    let mut lse = if p.save_lse { vec![f32::NEG_INFINITY; b * h * nq] } else { Vec::new() };
    for bi in 0..b {
        for hi in 0..h {
            let (bh, kb) = (bi * h + hi, (bi * h + hi) * nkv * hd);
            for qi in 0..nq {
                let max_k = if p.causal { nkv.min(p.past_len + qi + 1) } else { nkv };
                if max_k == 0 {
                    continue;
                }
                let qr = &qv[(bh * nq + qi) * hd..(bh * nq + qi + 1) * hd];
                let mut m = f32::NEG_INFINITY;
                for (kj, s) in sc[..max_k].iter_mut().enumerate() {
                    *s = dot_f32(qr, &kv[kb + kj * hd..kb + (kj + 1) * hd]) * p.scale;
                    m = m.max(*s);
                }
                let mut l = 0.0f32;
                for s in &mut sc[..max_k] {
                    *s = (*s - m).exp();
                    l += *s;
                }
                if p.save_lse {
                    lse[bh * nq + qi] = m + l.ln();
                }
                let inv_l = if l > 0.0 { 1.0 / l } else { 0.0 };
                let oo = if p.out_bnhd { ((bi * nq + qi) * h + hi) * hd } else { (bh * nq + qi) * hd };
                for (kj, &w) in sc[..max_k].iter().enumerate() {
                    axpy_f32(&mut out[oo..oo + hd], &vv[kb + kj * hd..kb + (kj + 1) * hd], w * inv_l);
                }
            }
        }
    }
    let o_sh = if p.out_bnhd { Shape::new(&[b, nq, h, hd]) } else { Shape::new(&[b, h, nq, hd]) };
    let l_t = p
        .save_lse
        .then(|| Tensor::from_storage(Storage::Cpu(CpuStorage::F32(lse)), Shape::new(&[b, h, nq])))
        .transpose()?;
    Ok((Tensor::from_storage(Storage::Cpu(CpuStorage::F32(out)), o_sh)?, l_t))
}

fn flash_attn_bwd_cpu_f32(
    [q, k, v, o, grad, lse]: [&Tensor; 6],
    p: FlashAttnParams,
    need: [bool; 3],
) -> Result<[Option<Tensor>; 3]> {
    let ((b, h, nq, hd), (_, _, nkv, _)) = (q.dims4()?, k.dims4()?);
    let (qv, kv, vv) = (q.to_vec::<f32>()?, k.to_vec::<f32>()?, v.to_vec::<f32>()?);
    let (ov, gv, lv) = (o.to_vec::<f32>()?, grad.to_vec::<f32>()?, lse.to_vec::<f32>()?);
    let mut dq = if need[0] { vec![0.0f32; b * h * nq * hd] } else { Vec::new() };
    let mut dk = if need[1] { vec![0.0f32; b * h * nkv * hd] } else { Vec::new() };
    let mut dv = if need[2] { vec![0.0f32; b * h * nkv * hd] } else { Vec::new() };
    for bi in 0..b {
        for hi in 0..h {
            let (bh, kb) = (bi * h + hi, (bi * h + hi) * nkv * hd);
            for qi in 0..nq {
                let (l_i, max_k) =
                    (lv[bh * nq + qi], if p.causal { nkv.min(p.past_len + qi + 1) } else { nkv });
                if max_k == 0 || l_i <= -1e37 {
                    continue;
                }
                let qo = (bh * nq + qi) * hd;
                let oo = if p.out_bnhd { ((bi * nq + qi) * h + hi) * hd } else { qo };
                let (qr, gr) = (&qv[qo..qo + hd], &gv[oo..oo + hd]);
                let d_i = dot_f32(&ov[oo..oo + hd], gr);
                for kj in 0..max_k {
                    let ko = kb + kj * hd;
                    let (kr, vr) = (&kv[ko..ko + hd], &vv[ko..ko + hd]);
                    let prob = (dot_f32(qr, kr) * p.scale - l_i).exp();
                    let ds = prob * (dot_f32(gr, vr) - d_i) * p.scale;
                    if need[0] {
                        axpy_f32(&mut dq[qo..qo + hd], kr, ds);
                    }
                    if need[1] {
                        axpy_f32(&mut dk[ko..ko + hd], qr, ds);
                    }
                    if need[2] {
                        axpy_f32(&mut dv[ko..ko + hd], gr, prob);
                    }
                }
            }
        }
    }
    let wrap = |on: bool, data: Vec<f32>, sh: &Shape| {
        on.then(|| Tensor::from_storage(Storage::Cpu(CpuStorage::F32(data)), sh.clone())).transpose()
    };
    Ok([wrap(need[0], dq, q.shape())?, wrap(need[1], dk, k.shape())?, wrap(need[2], dv, v.shape())?])
}

fn flash_attn_raw([q, k, v]: [&Tensor; 3], p: FlashAttnParams) -> Result<(Tensor, Option<Tensor>)> {
    const OP: &str = "flash_attn";
    let ((b, h, nq, hd), (_, _, nkv, _)) = (q.dims4()?, k.dims4()?);
    let o_shape = if p.out_bnhd { Shape::new(&[b, nq, h, hd]) } else { Shape::new(&[b, h, nq, hd]) };
    let (dev, dt) = (q.device(), q.dtype());
    if b == 0 || nq == 0 || nkv == 0 {
        let l = p
            .save_lse
            .then(|| Tensor::full_with([b, h, nq], f32::NEG_INFINITY as f64, DType::F32, dev))
            .transpose()?;
        return Ok((Tensor::zeros_with(o_shape, dt, dev)?, l));
    }
    if dev.is_cpu() && dt == DType::F32 {
        return flash_attn_cpu_f32([q, k, v], p);
    }
    if dt == DType::F16 && !crate::backend::computes_f16(dev) {
        return crate::with_no_grad(|| {
            let (q32, k32, v32) = (to_f32_detached(q)?, to_f32_detached(k)?, to_f32_detached(v)?);
            let (o32, l) = flash_attn_raw([&q32, &k32, &v32], p)?;
            Ok((o32.to_dtype(DType::F16)?, l))
        });
    }
    let be = q.backend()?;
    if let Some((os, ls)) =
        opt_unsupported(with_views_of([q, k, v], |[qv, kv, vv]| be.flash_attn(qv, kv, vv, &p)))?
    {
        return Ok((
            Tensor::wrap(os, o_shape, OP)?,
            ls.map(|s| Tensor::wrap(s, Shape::new(&[b, h, nq]), OP)).transpose()?,
        ));
    }
    crate::with_no_grad(|| {
        let (qc, kc, vc) = (
            to_f32_detached(q)?.to_device(Device::Cpu)?,
            to_f32_detached(k)?.to_device(Device::Cpu)?,
            to_f32_detached(v)?.to_device(Device::Cpu)?,
        );
        let (o, l) = flash_attn_cpu_f32([&qc, &kc, &vc], p)?;
        Ok((cast_dev_opt(Some(o), dev, dt)?.unwrap(), cast_dev_opt(l, dev, DType::F32)?))
    })
}

fn flash_attn_bwd_raw(
    [q, k, v, o, grad, lse]: [&Tensor; 6],
    p: FlashAttnParams,
    need: [bool; 3],
) -> Result<[Option<Tensor>; 3]> {
    const OP: &str = "flash_attn_backward";
    if !need.iter().any(|&x| x) {
        return Ok([None, None, None]);
    }
    let ((b, _, nq, _), (_, _, nkv, _)) = (q.dims4()?, k.dims4()?);
    if b == 0 || nq == 0 || nkv == 0 {
        return Ok([
            need[0].then(|| q.zeros_like()).transpose()?,
            need[1].then(|| k.zeros_like()).transpose()?,
            need[2].then(|| v.zeros_like()).transpose()?,
        ]);
    }
    let (dev, dt) = (q.device(), q.dtype());
    if dev.is_cpu() && dt == DType::F32 {
        return flash_attn_bwd_cpu_f32([q, k, v, o, &to_f32_detached(grad)?, lse], p, need);
    }
    if dt == DType::F16 && !crate::backend::computes_f16(dev) {
        return crate::with_no_grad(|| {
            let (q32, k32, v32, o32, g32) = (
                to_f32_detached(q)?,
                to_f32_detached(k)?,
                to_f32_detached(v)?,
                to_f32_detached(o)?,
                to_f32_detached(grad)?,
            );
            cast_dev3(flash_attn_bwd_raw([&q32, &k32, &v32, &o32, &g32, lse], p, need)?, dev, dt)
        });
    }
    let g_al = if grad.dtype() == dt { grad.detach() } else { crate::with_no_grad(|| grad.to_dtype(dt))? };
    let be = q.backend()?;
    if let Some([dqs, dks, dvs]) =
        opt_unsupported(with_views_of([q, k, v, o, &g_al, lse], |[qv, kv, vv, ov, gv, lv]| {
            be.flash_attn_backward(qv, kv, vv, ov, gv, lv, &p, need)
        }))?
    {
        return Ok([
            dqs.map(|s| Tensor::wrap(s, q.shape().clone(), OP)).transpose()?,
            dks.map(|s| Tensor::wrap(s, k.shape().clone(), OP)).transpose()?,
            dvs.map(|s| Tensor::wrap(s, v.shape().clone(), OP)).transpose()?,
        ]);
    }
    crate::with_no_grad(|| {
        let to_cpu = |t: &Tensor| to_f32_detached(t)?.to_device(Device::Cpu);
        let f = [to_cpu(q)?, to_cpu(k)?, to_cpu(v)?, to_cpu(o)?, to_cpu(grad)?, lse.to_device(Device::Cpu)?];
        cast_dev3(flash_attn_bwd_cpu_f32([&f[0], &f[1], &f[2], &f[3], &f[4], &f[5]], p, need)?, dev, dt)
    })
}

#[cfg(test)]
mod flash_attn_tests {
    use super::*;
    use crate::rng::Rng;
    use crate::testing::grad_check;

    #[test]
    fn flash_attn_and_fused_qkv_cpu_parity_and_grad_check() -> Result<()> {
        let mut rng = Rng::seed(505);
        for (causal, past_len, out_bnhd, nq, nkv) in
            [(false, 0, false, 6, 6), (true, 0, false, 5, 5), (true, 3, true, 4, 7), (false, 0, true, 1, 5)]
        {
            let (b, h, hd, scale) = (2, 2, 8, (8.0f32).powf(-0.5));
            let [q, k, v] = [nq, nkv, nkv].map(|n| Tensor::randn([b, h, n, hd], 0.0, 0.8, &mut rng));
            let got = Tensor::flash_attn_with(&q, &k, &v, scale, causal, past_len, out_bnhd)?;
            let mut s = q.mul_scalar(scale)?.matmul(&k.transpose(-2, -1)?)?;
            if causal {
                let mut m = vec![0.0f32; nq * nkv];
                for qi in 0..nq {
                    m[qi * nkv + (past_len + qi + 1).min(nkv)..(qi + 1) * nkv].fill(f32::NEG_INFINITY);
                }
                s = s.add(&Tensor::from_vec(m, [1, 1, nq, nkv])?)?;
            }
            let want = s.softmax(-1)?.matmul(&v)?;
            let want = if out_bnhd { want.transpose(1, 2)?.contiguous()? } else { want };
            assert!(
                got.to_vec::<f32>()?.iter().zip(want.to_vec::<f32>()?).all(|(a, b)| (a - b).abs() < 1e-5)
            );
            grad_check(
                |xs| Tensor::flash_attn_with(&xs[0], &xs[1], &xs[2], scale, causal, past_len, out_bnhd),
                &[q, k, v],
            )?;
        }
        let (b, h, gh, gw, hd) = (2, 2, 2, 3, 8);
        let qkv = Tensor::randn([b, gh * gw, 3 * h * hd], 0.0, 0.8, &mut rng);
        let [wq, wk] = [0, 1].map(|_| Tensor::randn([hd], 1.0, 0.2, &mut rng));
        let [th, tw] = [gh, gw].map(|g| Tensor::randn([g, hd / 4], 0.0, 1.0, &mut rng));
        let (ch, sh, cw, sw) = (th.cos()?, th.sin()?, tw.cos()?, tw.sin()?);
        let r = Some((&ch, &sh, &cw, &sw, gh, gw));
        grad_check(
            |xs| {
                xs[0].fused_qkv_flash_attn(
                    h,
                    true,
                    Some(&xs[1]),
                    Some(&xs[2]),
                    1e-6,
                    1e-6,
                    r,
                    (hd as f32).powf(-0.5),
                    false,
                    true,
                )
            },
            &[qkv, wq, wk],
        )
    }
}
