//! Layer normalisation ([`Tensor::layer_norm`]), fused LayerNorm + AdaLN modulation
//! ([`Tensor::layer_norm_adaln`]), RMS normalisation ([`Tensor::rms_norm`]),
//! group normalisation ([`Tensor::group_norm`]), and fused GroupNorm + FiLM + activation
//! ([`Tensor::group_norm_act`], [`Tensor::group_norm_film_act`]).

mod adaln;
mod group_film;
#[cfg(test)]
mod tests;

use smallvec::SmallVec;

use super::{
    cast_dtype, check_bwd_grad_f16, check_f16_or_same, opt_unsupported_f16, push_opt, with_views_dyn,
};
use crate::backend::NormAct;
use crate::{DType, Error, Result, Shape, Storage, Tensor};

/// The two conditioned operations share the input order, one saved statistics buffer
/// and the same five gradient slots. Plain layer, RMS and group norms have different
/// statistics and stay on their own paths.
#[derive(Clone, Copy)]
enum Modulation {
    AdaLn { outer: usize },
    Film { batch: usize, groups: usize, act: NormAct },
}

fn modulated_norm(
    x: &Tensor,
    params: [Option<&Tensor>; 4],
    eps: f32,
    kind: Modulation,
    op: &'static str,
) -> Result<Tensor> {
    let backend = x.backend()?;
    let mut inputs: SmallVec<[&Tensor; 5]> = smallvec::smallvec![x];
    let indices = params.map(|p| push_opt(&mut inputs, p));
    let fused = opt_unsupported_f16(
        x.dtype() == DType::F16,
        with_views_dyn(&inputs, |v| {
            let [w, b, scale, shift] = indices.map(|idx| idx.map(|i| v[i]));
            match kind {
                Modulation::AdaLn { .. } => backend.layer_norm_adaln(v[0], w, b, scale, shift, eps),
                Modulation::Film { groups, act, .. } => {
                    backend.group_norm_film_act(v[0], groups, w, b, scale, shift, eps, act)
                }
            }
        }),
    )?;
    let Some((output, stats)) = fused else {
        return modulated_fallback(x, params, eps, kind);
    };
    let out = Tensor::wrap(output, x.shape().clone(), op)?;
    if !Tensor::needs_track(&inputs) {
        return Ok(out);
    }

    let shape = match kind {
        Modulation::AdaLn { outer } => [outer, 2],
        Modulation::Film { batch, groups, .. } => [batch * groups, 3],
    };
    let stats = Tensor::wrap(stats, Shape::new(&shape), op)?;
    let saved = smallvec::smallvec![stats.saved_cell()];
    let [dw, db, dscale, dshift] = params.map(|p| p.is_some_and(Tensor::requires_grad));
    let need = [x.requires_grad(), dw, db, dscale, dshift];
    let (x, params) = (x.captured(), params.map(|p| p.map(Tensor::captured)));
    Ok(out.track_saved_cells(op, &inputs, saved, move |g| {
        let f32_on_f16 = check_bwd_grad_f16(&x, g, op)?;
        let params = params.each_ref().map(Option::as_ref);
        let result = if f32_on_f16 {
            None
        } else {
            let backend = x.backend()?;
            let mut inputs: SmallVec<[&Tensor; 7]> = smallvec::smallvec![&x, g, &stats];
            let indices = params.map(|p| push_opt(&mut inputs, p));
            opt_unsupported_f16(
                x.dtype() == DType::F16,
                with_views_dyn(&inputs, |v| {
                    let [w, b, scale, shift] = indices.map(|idx| idx.map(|i| v[i]));
                    match kind {
                        Modulation::AdaLn { .. } => {
                            backend.layer_norm_adaln_backward(v[0], v[1], w, b, scale, shift, v[2], need)
                        }
                        Modulation::Film { groups, act, .. } => backend.group_norm_film_act_backward(
                            v[0], v[1], groups, w, b, scale, shift, v[2], act, need,
                        ),
                    }
                }),
            )?
        };
        let Some([dx, dw, db, dscale, dshift]) = result else {
            let [w, b, scale, shift] = params;
            return match kind {
                Modulation::AdaLn { .. } => {
                    adaln::layer_norm_adaln_backward_composite(&x, g, w, b, scale, shift, &stats, need)
                }
                Modulation::Film { groups, act, .. } => group_film::group_norm_film_act_backward_composite(
                    &x, g, groups, w, b, scale, shift, &stats, act, need,
                ),
            };
        };
        wrap_norm_grads(dx, x.shape(), params.into_iter().zip([dw, db, dscale, dshift]), op)
    }))
}

/// Compose the same operation when the backend lacks the fused kernel.
fn modulated_fallback(
    x: &Tensor,
    [w, b, scale, shift]: [Option<&Tensor>; 4],
    eps: f32,
    kind: Modulation,
) -> Result<Tensor> {
    if x.dtype() == DType::F16 {
        let x = x.to_dtype(DType::F32)?;
        let promote = |p: Option<&Tensor>| p.map(|t| t.to_dtype(DType::F32)).transpose();
        let params = [promote(w)?, promote(b)?, promote(scale)?, promote(shift)?];
        return modulated_fallback(&x, params.each_ref().map(Option::as_ref), eps, kind)?
            .to_dtype(DType::F16);
    }
    let (shape, mut y, act) = match kind {
        Modulation::AdaLn { .. } => {
            (adaln::adaln_broadcast_shape(x.dims()), x.layer_norm(w, b, eps)?, NormAct::None)
        }
        Modulation::Film { groups, act, .. } => {
            let (n, c, _, _) = x.dims4()?;
            (Shape::new(&[n, c, 1, 1]), x.group_norm(groups, w, b, eps)?, act)
        }
    };
    let broadcast = |p: &Tensor| if p.shape() == &shape { Ok(p.clone()) } else { p.reshape(&shape) };
    if let Some(s) = scale {
        y = y.mul(&broadcast(s)?.add_scalar(1.0)?)?;
    }
    if let Some(t) = shift {
        y = y.add(&broadcast(t)?)?;
    }
    match act {
        NormAct::None => Ok(y),
        NormAct::Gelu => y.gelu(),
        NormAct::Silu => y.silu(),
    }
}

/// Parameter slots must follow the present inputs, including placeholders for frozen tensors.
fn modulated_grads(
    dx: Option<Tensor>,
    du: Option<&Tensor>,
    xh: Option<&Tensor>,
    [w, b, scale, shift]: [Option<&Tensor>; 4],
    [_, need_w, need_b, _, _]: [bool; 5],
    [dscale, dshift]: [Option<Tensor>; 2],
    dims: &[usize],
) -> Result<SmallVec<[Option<Tensor>; 2]>> {
    let mut out = smallvec::smallvec![dx];
    if let Some(w) = w {
        out.push(
            need_w
                .then(|| cast_dtype(du.unwrap().mul(xh.unwrap())?.sum(dims, false)?, w.dtype()))
                .transpose()?,
        );
    }
    if let Some(b) = b {
        out.push(need_b.then(|| cast_dtype(du.unwrap().sum(dims, false)?, b.dtype())).transpose()?);
    }
    if scale.is_some() {
        out.push(dscale);
    }
    if shift.is_some() {
        out.push(dshift);
    }
    Ok(out)
}

fn check_norm_args(
    x: &Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: f32,
    op: &'static str,
) -> Result<(usize, usize)> {
    x.check_float(op)?;
    if x.rank() == 0 {
        return Err(Error::invalid_shape(op, x.shape(), "needs rank >= 1"));
    }
    let d = x.dims()[x.rank() - 1];
    if d == 0 {
        return Err(Error::invalid_shape(op, x.shape(), "last dimension must be non-zero"));
    }
    if !eps.is_finite() || eps < 0.0 {
        return Err(Error::invalid_arg(op, format!("eps must be finite and >= 0 (got {eps})")));
    }
    for param in [weight, bias].into_iter().flatten() {
        check_f16_or_same(x, param, op)?;
        if param.dims() != [d] {
            return Err(Error::ShapeMismatch { op, lhs: Shape::new(&[d]), rhs: param.shape().clone() });
        }
    }
    Ok((x.numel() / d, d))
}

pub(super) fn check_group_norm_base(
    x: &Tensor,
    num_groups: usize,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: f32,
    op: &'static str,
) -> Result<(usize, usize, usize, usize)> {
    x.check_float(op)?;
    if x.rank() != 4 {
        return Err(Error::invalid_shape(op, x.shape(), "expected NCHW (rank 4)"));
    }
    let [n, c, h, w] = [x.dims()[0], x.dims()[1], x.dims()[2], x.dims()[3]];
    if num_groups == 0 {
        return Err(Error::invalid_arg(op, "num_groups must be positive"));
    }
    if c == 0 {
        return Err(Error::invalid_shape(op, x.shape(), "channel dimension must be non-zero"));
    }
    if !c.is_multiple_of(num_groups) {
        return Err(Error::invalid_arg(
            op,
            format!("channels {c} must be divisible by num_groups {num_groups}"),
        ));
    }
    if h == 0 || w == 0 {
        return Err(Error::invalid_shape(op, x.shape(), "spatial dimensions must be non-zero"));
    }
    if !eps.is_finite() || eps < 0.0 {
        return Err(Error::invalid_arg(op, format!("eps must be finite and >= 0 (got {eps})")));
    }
    for param in [weight, bias].into_iter().flatten() {
        check_f16_or_same(x, param, op)?;
        if param.dims() != [c] {
            return Err(Error::ShapeMismatch { op, lhs: Shape::new(&[c]), rhs: param.shape().clone() });
        }
    }
    Ok((n, c, h, w))
}

pub(super) fn empty_or_unused_norm_grads(
    x: &Tensor,
    params: &[Option<&Tensor>],
    need: &[bool],
    empty: bool,
) -> Result<Option<SmallVec<[Option<Tensor>; 2]>>> {
    if empty {
        let mut out: SmallVec<[Option<Tensor>; 2]> =
            smallvec::smallvec![need[0].then(|| x.zeros_like()).transpose()?];
        for (p, &n) in params.iter().zip(&need[1..]) {
            if let Some(t) = p {
                out.push(n.then(|| t.zeros_like()).transpose()?);
            }
        }
        return Ok(Some(out));
    }
    if !need.iter().any(|&v| v) {
        let mut out: SmallVec<[Option<Tensor>; 2]> = smallvec::smallvec![None];
        out.extend(params.iter().filter(|p| p.is_some()).map(|_| None));
        return Ok(Some(out));
    }
    Ok(None)
}

pub(super) fn wrap_norm_grads<'a>(
    dx: Option<Storage>,
    x_shape: &Shape,
    params: impl IntoIterator<Item = (Option<&'a Tensor>, Option<Storage>)>,
    op: &'static str,
) -> Result<SmallVec<[Option<Tensor>; 2]>> {
    let mut gs: SmallVec<[Option<Tensor>; 2]> =
        smallvec::smallvec![dx.map(|s| Tensor::wrap(s, x_shape.clone(), op)).transpose()?];
    for (p, s) in params {
        if let Some(t) = p {
            gs.push(s.map(|s| cast_dtype(Tensor::wrap(s, t.shape().clone(), op)?, t.dtype())).transpose()?);
        }
    }
    Ok(gs)
}

impl Tensor {
    /// Layer normalisation over the last dimension `d`: `((x - mean) / sqrt(var + eps)) * weight + bias`.
    pub fn layer_norm(&self, weight: Option<&Tensor>, bias: Option<&Tensor>, eps: f32) -> Result<Tensor> {
        self.norm_impl(weight, bias, eps, true)
    }

    /// RMS normalisation over the last dimension `d`: `(x / sqrt(mean(x^2) + eps)) * weight`.
    pub fn rms_norm(&self, weight: Option<&Tensor>, eps: f32) -> Result<Tensor> {
        self.norm_impl(weight, None, eps, false)
    }

    /// Group normalisation over an NCHW `[N, C, H, W]` tensor, normalising each group of `C / num_groups`
    /// channels over `(C / num_groups, H, W)` and applying optional per-channel `weight` and `bias` (`[C]`).
    pub fn group_norm(
        &self,
        num_groups: usize,
        weight: Option<&Tensor>,
        bias: Option<&Tensor>,
        eps: f32,
    ) -> Result<Tensor> {
        let op = "group_norm";
        let (n, c, h, w) = check_group_norm_base(self, num_groups, weight, bias, eps, op)?;
        let b = self.backend()?;
        let mut ts: SmallVec<[&Tensor; 3]> = smallvec::smallvec![self];
        let (wi, bi) = (push_opt(&mut ts, weight), push_opt(&mut ts, bias));
        let fused = opt_unsupported_f16(
            self.dtype() == DType::F16,
            with_views_dyn(&ts, |v| b.group_norm(v[0], num_groups, wi.map(|i| v[i]), bi.map(|i| v[i]), eps)),
        )?;
        let Some((ys, ss)) = fused else {
            if self.dtype() == DType::F16 {
                let (x32, w32, b32) = (
                    self.to_dtype(DType::F32)?,
                    weight.map(|t| t.to_dtype(DType::F32)).transpose()?,
                    bias.map(|t| t.to_dtype(DType::F32)).transpose()?,
                );
                return x32.group_norm(num_groups, w32.as_ref(), b32.as_ref(), eps)?.to_dtype(DType::F16);
            }
            let y = self
                .reshape([n * num_groups, (c / num_groups) * h * w])?
                .layer_norm(None, None, eps)?
                .reshape([n, c, h, w])?;
            let y = match weight {
                Some(wt) => y.mul(&wt.reshape([1, c, 1, 1])?)?,
                None => y,
            };
            return match bias {
                Some(bt) => y.add(&bt.reshape([1, c, 1, 1])?),
                None => Ok(y),
            };
        };
        let out = Tensor::wrap(ys, self.shape().clone(), op)?;
        if !Tensor::needs_track(&ts) {
            return Ok(out);
        }
        let stats = Tensor::wrap(ss, Shape::new(&[n * num_groups, 3]), op)?;
        let saved: SmallVec<[_; 1]> = smallvec::smallvec![stats.saved_cell()];
        let need = (
            self.requires_grad(),
            weight.is_some_and(Tensor::requires_grad),
            bias.is_some_and(Tensor::requires_grad),
        );
        let (x, w_inp, b_inp) = (self.captured(), weight.map(Tensor::captured), bias.map(Tensor::captured));
        Ok(out.track_saved_cells(op, &ts, saved, move |g| {
            let f32_on_f16 = check_bwd_grad_f16(&x, g, op)?;
            let res = if f32_on_f16 {
                None
            } else {
                let b = x.backend()?;
                let mut bts: SmallVec<[&Tensor; 4]> = smallvec::smallvec![&x, g, &stats];
                let wi = push_opt(&mut bts, w_inp.as_ref());
                opt_unsupported_f16(
                    x.dtype() == DType::F16,
                    with_views_dyn(&bts, |v| {
                        b.group_norm_backward(
                            v[0],
                            v[1],
                            num_groups,
                            wi.map(|i| v[i]),
                            v[2],
                            need.0,
                            need.1,
                            need.2,
                        )
                    }),
                )?
            };
            let Some((dxs, dws, dbs)) = res else {
                return group_norm_backward_composite(
                    &x,
                    g,
                    num_groups,
                    w_inp.as_ref(),
                    b_inp.as_ref(),
                    &stats,
                    need,
                );
            };
            wrap_norm_grads(dxs, x.shape(), [(w_inp.as_ref(), dws), (b_inp.as_ref(), dbs)], op)
        }))
    }

    fn norm_impl(
        &self,
        weight: Option<&Tensor>,
        bias: Option<&Tensor>,
        eps: f32,
        is_layer: bool,
    ) -> Result<Tensor> {
        let op = if is_layer { "layer_norm" } else { "rms_norm" };
        let (outer, _d) = check_norm_args(self, weight, bias, eps, op)?;

        let b = self.backend()?;
        let mut ts: SmallVec<[&Tensor; 3]> = smallvec::smallvec![self];
        let (wi, bi) = (push_opt(&mut ts, weight), push_opt(&mut ts, bias));
        let fused = opt_unsupported_f16(
            self.dtype() == DType::F16,
            with_views_dyn(&ts, |v| {
                if is_layer {
                    b.layer_norm(v[0], wi.map(|i| v[i]), bi.map(|i| v[i]), eps)
                        .map(|(y, m, r)| (y, Some(m), r))
                } else {
                    b.rms_norm(v[0], wi.map(|i| v[i]), eps).map(|(y, r)| (y, None, r))
                }
            }),
        )?;
        let Some((ys, ms, rs)) = fused else {
            if self.dtype() == DType::F16 {
                let (x32, w32, b32) = (
                    self.to_dtype(DType::F32)?,
                    weight.map(|w| w.to_dtype(DType::F32)).transpose()?,
                    bias.map(|b| b.to_dtype(DType::F32)).transpose()?,
                );
                return x32.norm_impl(w32.as_ref(), b32.as_ref(), eps, is_layer)?.to_dtype(DType::F16);
            }
            let u = if is_layer { self.sub(&self.mean(-1, true)?)? } else { self.clone() };
            let mut y = scaled_normalize(&u, eps)?;
            if let Some(w) = weight {
                y = y.mul(w)?;
            }
            if let Some(bt) = bias {
                y = y.add(bt)?;
            }
            return Ok(y);
        };
        let out = Tensor::wrap(ys, self.shape().clone(), op)?;
        if !Tensor::needs_track(&ts) {
            return Ok(out);
        }
        let mean = ms.map(|s| Tensor::wrap(s, Shape::new(&[outer]), op)).transpose()?;
        let rstd = Tensor::wrap(rs, Shape::new(&[outer]), op)?;
        let mut saved: SmallVec<[_; 1]> = SmallVec::new();
        if let Some(m) = &mean {
            saved.push(m.saved_cell());
        }
        saved.push(rstd.saved_cell());
        let (need_w, need_b) =
            (weight.is_some_and(Tensor::requires_grad), bias.is_some_and(Tensor::requires_grad));
        let (x, w_inp, b_inp) = (self.captured(), weight.map(Tensor::captured), bias.map(Tensor::captured));
        Ok(out.track_saved_cells(op, &ts, saved, move |g| {
            let f32_on_f16 = check_bwd_grad_f16(&x, g, op)?;
            let res = if f32_on_f16 {
                None
            } else {
                let b = x.backend()?;
                let mut bts: SmallVec<[&Tensor; 5]> = smallvec::smallvec![&x, g, &rstd];
                let (mi, wi) = (push_opt(&mut bts, mean.as_ref()), push_opt(&mut bts, w_inp.as_ref()));
                opt_unsupported_f16(
                    x.dtype() == DType::F16,
                    with_views_dyn(&bts, |v| {
                        if let Some(mi) = mi {
                            b.layer_norm_backward(v[0], v[1], wi.map(|i| v[i]), v[mi], v[2], need_w, need_b)
                        } else {
                            b.rms_norm_backward(v[0], v[1], wi.map(|i| v[i]), v[2], need_w)
                                .map(|(dx, dw)| (dx, dw, None))
                        }
                    }),
                )?
            };
            let Some((dxs, dws, dbs)) = res else {
                return norm_backward_composite(
                    &x,
                    g,
                    w_inp.as_ref(),
                    b_inp.as_ref(),
                    mean.as_ref(),
                    &rstd,
                    (need_w, need_b),
                );
            };
            wrap_norm_grads(Some(dxs), x.shape(), [(w_inp.as_ref(), dws), (b_inp.as_ref(), dbs)], op)
        }))
    }
}

pub(super) fn scaled_normalize(u: &Tensor, eps: f32) -> Result<Tensor> {
    if u.numel() == 0 {
        return Ok(u.clone());
    }
    let eps_sqrt = eps.sqrt();
    let s = crate::with_no_grad(|| -> Result<Tensor> {
        let raw = u.abs()?.max(-1, true)?.maximum_scalar(eps_sqrt)?;
        raw.gt_scalar(0.0)?.mul(&raw.lt_scalar(f32::INFINITY)?)?.where_cond(&raw, &u.scalar_like(1.0)?)
    })?;
    let (us, eps_scaled) = (u.div(&s)?, s.rdiv_scalar(eps_sqrt)?.square()?);
    us.mul(&us.square()?.mean(-1, true)?.add(&eps_scaled)?.rsqrt()?)
}

fn norm_backward_composite(
    x: &Tensor,
    g: &Tensor,
    w: Option<&Tensor>,
    b: Option<&Tensor>,
    mean: Option<&Tensor>,
    rstd: &Tensor,
    (need_w, need_b): (bool, bool),
) -> Result<SmallVec<[Option<Tensor>; 2]>> {
    let (x32, g32) = (cast_dtype(x.clone(), DType::F32)?, cast_dtype(g.clone(), DType::F32)?);
    let w32 = w.map(|t| cast_dtype(t.clone(), DType::F32)).transpose()?;
    let stat_shape = x32.shape().with_dim(x32.rank() - 1, 1);
    let r = rstd.reshape(&stat_shape)?;
    let xh = match mean {
        Some(m) => x32.sub(&m.reshape(&stat_shape)?)?.mul(&r)?,
        None => x32.mul(&r)?,
    };
    let gw = match &w32 {
        Some(wt) => g32.mul(wt)?,
        None => g32.clone(),
    };
    let dx32 = if mean.is_some() {
        r.mul(&ln_d_centered(&gw, &xh)?)?
    } else {
        let c2 = gw.mul(&xh)?.mean(-1, true)?;
        r.mul(&gw.sub(&xh.mul(&c2)?)?)?
    };
    let mut out: SmallVec<[Option<Tensor>; 2]> = smallvec::smallvec![Some(cast_dtype(dx32, x.dtype())?)];
    let reduce_dims: crate::shape::DimVec = (0..x32.rank() - 1).collect();
    let sum_outer = |t: Tensor, dt: DType| -> Result<Tensor> {
        cast_dtype(if reduce_dims.is_empty() { t } else { t.sum(&reduce_dims, false)? }, dt)
    };
    if let Some(wt) = w {
        out.push(need_w.then(|| sum_outer(g32.mul(&xh)?, wt.dtype())).transpose()?);
    }
    if let Some(bt) = b {
        out.push(need_b.then(|| sum_outer(g32.clone(), bt.dtype())).transpose()?);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn group_norm_backward_composite(
    x: &Tensor,
    g: &Tensor,
    num_groups: usize,
    w: Option<&Tensor>,
    b: Option<&Tensor>,
    stats: &Tensor,
    (need_x, need_w, need_b): (bool, bool, bool),
) -> Result<SmallVec<[Option<Tensor>; 2]>> {
    let (n, c, h, wi) = x.dims4()?;
    if let Some(early) = empty_or_unused_norm_grads(x, &[w, b], &[need_x, need_w, need_b], n == 0)? {
        return Ok(early);
    }
    let g32 = cast_dtype(g.clone(), DType::F32)?;
    let group_size = (c / num_groups) * h * wi;
    let xh_g = (need_x || need_w)
        .then(|| gn_xh_grouped(&cast_dtype(x.clone(), DType::F32)?, stats, n * num_groups, group_size))
        .transpose()?;
    let dx = need_x
        .then(|| {
            let dx32 = gn_dx_from_du(&g32, xh_g.as_ref().unwrap(), w, stats, (n, c, h, wi, num_groups))?;
            cast_dtype(dx32, x.dtype())
        })
        .transpose()?;
    let mut out: SmallVec<[Option<Tensor>; 2]> = smallvec::smallvec![dx];
    if let Some(wt) = w {
        let xh = need_w.then(|| xh_g.as_ref().unwrap().reshape([n, c, h, wi])).transpose()?;
        out.push(xh.map(|xh| cast_dtype(g32.mul(&xh)?.sum([0, 2, 3], false)?, wt.dtype())).transpose()?);
    }
    if let Some(bt) = b {
        out.push(need_b.then(|| cast_dtype(g32.sum([0, 2, 3], false)?, bt.dtype())).transpose()?);
    }
    Ok(out)
}

/// Centered LayerNorm/GroupNorm backward gradient `gw - (mean(gw) - mean(xh) * c2 + xh * c2)` along `-1`.
pub(super) fn ln_d_centered(gw: &Tensor, xh: &Tensor) -> Result<Tensor> {
    let c2 = gw.mul(xh)?.mean(-1, true)?;
    let c1_adj = gw.mean(-1, true)?.sub(&xh.mean(-1, true)?.mul(&c2)?)?;
    gw.sub(&c1_adj.add(&xh.mul(&c2)?)?)
}

/// Reconstruct normalized GroupNorm activations `[groups, group_size]` in `F32` from saved `stats`.
pub(super) fn gn_xh_grouped(
    x32: &Tensor,
    stats: &Tensor,
    groups: usize,
    group_size: usize,
) -> Result<Tensor> {
    let (mean, rstd_s, scale) = (stats.narrow(1, 0, 1)?, stats.narrow(1, 1, 1)?, stats.narrow(1, 2, 1)?);
    x32.reshape([groups, group_size])?.mul(&scale)?.sub(&mean.mul(&scale)?)?.mul(&rstd_s)
}

/// Extreme-scale-safe composite GroupNorm `dx` in `F32` given upstream `du` (`[n, c, h, wi]`),
/// normalised `xh_g` (`[n * num_groups, group_size]`), optional channel `weight`, and `stats [n * G, 3]`.
pub(super) fn gn_dx_from_du(
    du: &Tensor,
    xh_g: &Tensor,
    w: Option<&Tensor>,
    stats: &Tensor,
    (n, c, h, wi, num_groups): (usize, usize, usize, usize, usize),
) -> Result<Tensor> {
    let group_size = (c / num_groups) * h * wi;
    let (rstd_s, scale) = (stats.narrow(1, 1, 1)?, stats.narrow(1, 2, 1)?);
    let w32 = w.map(|t| cast_dtype(t.clone(), DType::F32)).transpose()?;
    let gw = match &w32 {
        Some(wt) => du.mul(&wt.reshape([1, c, 1, 1])?)?,
        None => du.clone(),
    };
    let gw_g = gw.reshape([n * num_groups, group_size])?;
    let d_centered = ln_d_centered(&gw_g, xh_g)?;
    let combined = rstd_s.mul(&scale)?;
    let combined_abs = combined.abs()?;
    let use_combined =
        combined_abs.ge_scalar(f32::MIN_POSITIVE)?.mul(&combined_abs.lt_scalar(f32::INFINITY)?)?;
    let (dx_combined, dx_staged) = (d_centered.mul(&combined)?, d_centered.mul(&rstd_s)?.mul(&scale)?);
    use_combined.where_cond(&dx_combined, &dx_staged)?.reshape([n, c, h, wi])
}
