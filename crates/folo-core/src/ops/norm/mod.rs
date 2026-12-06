//! Layer normalisation ([`Tensor::layer_norm`]), fused LayerNorm + AdaLN modulation
//! ([`Tensor::layer_norm_adaln`]), RMS normalisation ([`Tensor::rms_norm`]),
//! group normalisation ([`Tensor::group_norm`]), and fused GroupNorm + FiLM + activation
//! ([`Tensor::group_norm_act`], [`Tensor::group_norm_film_act`]).

mod adaln;
mod group_film;
#[cfg(test)]
mod tests;

use smallvec::SmallVec;

use super::with_views_dyn;
use crate::{DType, Error, Result, Shape, Tensor};

/// Maps `NotSupported` (and, for already-validated `F16` calls, `UnsupportedDType`/`DTypeMismatch` from
/// backends whose norm hooks only implement `F32`) to `Ok(None)` so the caller falls back cleanly.
pub(super) fn opt_norm_unsupported<T>(f16: bool, r: Result<T>) -> Result<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(Error::NotSupported { .. }) => Ok(None),
        Err(Error::UnsupportedDType { .. } | Error::DTypeMismatch { .. }) if f16 => Ok(None),
        Err(e) => Err(e),
    }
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
        x.check_same_device(param, op)?;
        if !(x.dtype() == DType::F16 && param.dtype() == DType::F32) {
            param.check_float_like(x, op)?;
        }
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
    let d = x.dims();
    let (n, c, h, w) = (d[0], d[1], d[2], d[3]);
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
        x.check_same_device(param, op)?;
        if !(x.dtype() == DType::F16 && param.dtype() == DType::F32) {
            param.check_float_like(x, op)?;
        }
        if param.dims() != [c] {
            return Err(Error::ShapeMismatch { op, lhs: Shape::new(&[c]), rhs: param.shape().clone() });
        }
    }
    Ok((n, c, h, w))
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
        let wi = weight.map(|t| {
            ts.push(t);
            ts.len() - 1
        });
        let bi = bias.map(|t| {
            ts.push(t);
            ts.len() - 1
        });
        let fused = opt_norm_unsupported(
            self.dtype() == DType::F16,
            with_views_dyn(&ts, |v| b.group_norm(v[0], num_groups, wi.map(|i| v[i]), bi.map(|i| v[i]), eps)),
        )?;
        let Some((ys, ss)) = fused else {
            if self.dtype() == DType::F16 {
                let x32 = self.to_dtype(DType::F32)?;
                let w32 = weight.map(|t| t.to_dtype(DType::F32)).transpose()?;
                let b32 = bias.map(|t| t.to_dtype(DType::F32)).transpose()?;
                return x32.group_norm(num_groups, w32.as_ref(), b32.as_ref(), eps)?.to_dtype(DType::F16);
            }
            let group_size = (c / num_groups) * h * w;
            let y = self
                .reshape([n * num_groups, group_size])?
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
        let ng = n * num_groups;
        let stats = Tensor::wrap(ss, Shape::new(&[ng, 3]), op)?;
        let saved: SmallVec<[_; 1]> = smallvec::smallvec![stats.saved_cell()];
        let (x_inp, x, w_inp, b_inp) = (self.clone(), self.detach(), weight.cloned(), bias.cloned());
        Ok(out.track_saved_cells(op, &ts, saved, move |g| {
            x.check_same_device(g, op)?;
            let f32_seed_on_f16 = x.dtype() == DType::F16 && g.dtype() == DType::F32;
            if !f32_seed_on_f16 {
                g.check_float_like(&x, op)?;
            }
            let need_x = x_inp.requires_grad();
            let need_w = w_inp.as_ref().is_some_and(Tensor::requires_grad);
            let need_b = b_inp.as_ref().is_some_and(Tensor::requires_grad);
            let res = if f32_seed_on_f16 {
                None
            } else {
                let b = x.backend()?;
                let mut bts: SmallVec<[&Tensor; 4]> = smallvec::smallvec![&x, g, &stats];
                let wi = w_inp.as_ref().map(|wt| {
                    bts.push(wt);
                    bts.len() - 1
                });
                opt_norm_unsupported(
                    x.dtype() == DType::F16,
                    with_views_dyn(&bts, |v| {
                        b.group_norm_backward(
                            v[0],
                            v[1],
                            num_groups,
                            wi.map(|i| v[i]),
                            v[2],
                            need_x,
                            need_w,
                            need_b,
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
                    (need_x, need_w, need_b),
                );
            };
            let dx = dxs.map(|s| Tensor::wrap(s, x.shape().clone(), op)).transpose()?;
            let mut gs: SmallVec<[Option<Tensor>; 2]> = smallvec::smallvec![dx];
            if let Some(wt) = &w_inp {
                gs.push(wrap_param_grad(dws, Shape::new(&[c]), wt.dtype(), op)?);
            }
            if let Some(bt) = &b_inp {
                gs.push(wrap_param_grad(dbs, Shape::new(&[c]), bt.dtype(), op)?);
            }
            Ok(gs)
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
        let (outer, d) = check_norm_args(self, weight, bias, eps, op)?;

        let b = self.backend()?;
        let mut ts: SmallVec<[&Tensor; 3]> = smallvec::smallvec![self];
        let wi = weight.map(|t| {
            ts.push(t);
            ts.len() - 1
        });
        let bi = bias.map(|t| {
            ts.push(t);
            ts.len() - 1
        });
        let fused = opt_norm_unsupported(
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
        let (x, w_inp, b_inp) = (self.detach(), weight.cloned(), bias.cloned());
        Ok(out.track_saved_cells(op, &ts, saved, move |g| {
            x.check_same_device(g, op)?;
            let f32_seed_on_f16 = x.dtype() == DType::F16 && g.dtype() == DType::F32;
            if !f32_seed_on_f16 {
                g.check_float_like(&x, op)?;
            }
            let need_w = w_inp.as_ref().is_some_and(Tensor::requires_grad);
            let need_b = b_inp.as_ref().is_some_and(Tensor::requires_grad);
            let res = if f32_seed_on_f16 {
                None
            } else {
                let b = x.backend()?;
                let mut bts: SmallVec<[&Tensor; 5]> = smallvec::smallvec![&x, g, &rstd];
                let mi = mean.as_ref().map(|m| {
                    bts.push(m);
                    bts.len() - 1
                });
                let wi = w_inp.as_ref().map(|wt| {
                    bts.push(wt);
                    bts.len() - 1
                });
                opt_norm_unsupported(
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
            let mut gs: SmallVec<[Option<Tensor>; 2]> =
                smallvec::smallvec![Some(Tensor::wrap(dxs, x.shape().clone(), op)?)];
            if let Some(wt) = &w_inp {
                gs.push(wrap_param_grad(dws, Shape::new(&[d]), wt.dtype(), op)?);
            }
            if let Some(bt) = &b_inp {
                gs.push(wrap_param_grad(dbs, Shape::new(&[d]), bt.dtype(), op)?);
            }
            Ok(gs)
        }))
    }
}

pub(super) fn wrap_param_grad(
    s: Option<crate::Storage>,
    shape: Shape,
    target_dtype: DType,
    op: &'static str,
) -> Result<Option<Tensor>> {
    s.map(|s| {
        let t = Tensor::wrap(s, shape, op)?;
        if t.dtype() == target_dtype { Ok(t) } else { t.to_dtype(target_dtype) }
    })
    .transpose()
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
    let x_dt = x.dtype();
    let x32 = if x_dt == DType::F32 { x.clone() } else { x.to_dtype(DType::F32)? };
    let g32 = if g.dtype() == DType::F32 { g.clone() } else { g.to_dtype(DType::F32)? };
    let w32 = w
        .map(|wt| if wt.dtype() == DType::F32 { Ok(wt.clone()) } else { wt.to_dtype(DType::F32) })
        .transpose()?;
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
    let c2 = gw.mul(&xh)?.mean(-1, true)?;
    let dx32 = if mean.is_some() {
        let c1_adj = gw.mean(-1, true)?.sub(&xh.mean(-1, true)?.mul(&c2)?)?;
        r.mul(&gw.sub(&c1_adj.add(&xh.mul(&c2)?)?)?)?
    } else {
        r.mul(&gw.sub(&xh.mul(&c2)?)?)?
    };
    let dx = if x_dt == DType::F32 { dx32 } else { dx32.to_dtype(x_dt)? };
    let mut out: SmallVec<[Option<Tensor>; 2]> = smallvec::smallvec![Some(dx)];
    let reduce_dims: crate::shape::DimVec = (0..x32.rank() - 1).collect();
    let sum_outer = |t: Tensor, dt: DType| -> Result<Tensor> {
        let s = if reduce_dims.is_empty() { t } else { t.sum(&reduce_dims, false)? };
        if dt == DType::F32 { Ok(s) } else { s.to_dtype(dt) }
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
    let x_dt = x.dtype();
    if n == 0 {
        let mut out: SmallVec<[Option<Tensor>; 2]> =
            smallvec::smallvec![need_x.then(|| x.zeros_like()).transpose()?];
        if let Some(wt) = w {
            out.push(need_w.then(|| wt.zeros_like()).transpose()?);
        }
        if let Some(bt) = b {
            out.push(need_b.then(|| bt.zeros_like()).transpose()?);
        }
        return Ok(out);
    }
    if !need_x && !need_w && !need_b {
        let mut out: SmallVec<[Option<Tensor>; 2]> = smallvec::smallvec![None];
        if w.is_some() {
            out.push(None);
        }
        if b.is_some() {
            out.push(None);
        }
        return Ok(out);
    }
    let g32 = if g.dtype() == DType::F32 { g.clone() } else { g.to_dtype(DType::F32)? };
    let group_size = (c / num_groups) * h * wi;
    let xh_g = if need_x || need_w {
        let x32 = if x_dt == DType::F32 { x.clone() } else { x.to_dtype(DType::F32)? };
        let mean = stats.narrow(1, 0, 1)?;
        let rstd_s = stats.narrow(1, 1, 1)?;
        let scale = stats.narrow(1, 2, 1)?;
        Some(x32.reshape([n * num_groups, group_size])?.mul(&scale)?.sub(&mean.mul(&scale)?)?.mul(&rstd_s)?)
    } else {
        None
    };
    let dx = if need_x {
        let xh_g = xh_g.as_ref().unwrap();
        let dx32 = gn_dx_from_du(&g32, xh_g, w, stats, (n, c, h, wi, num_groups))?;
        Some(if x_dt == DType::F32 { dx32 } else { dx32.to_dtype(x_dt)? })
    } else {
        None
    };
    let mut out: SmallVec<[Option<Tensor>; 2]> = smallvec::smallvec![dx];
    let sum_ch = |t: Tensor, dt: DType| -> Result<Tensor> {
        let s = t.sum([0, 2, 3], false)?;
        if dt == DType::F32 { Ok(s) } else { s.to_dtype(dt) }
    };
    if let Some(wt) = w {
        let xh = need_w.then(|| xh_g.as_ref().unwrap().reshape([n, c, h, wi])).transpose()?;
        out.push(xh.map(|xh| sum_ch(g32.mul(&xh)?, wt.dtype())).transpose()?);
    }
    if let Some(bt) = b {
        out.push(need_b.then(|| sum_ch(g32.clone(), bt.dtype())).transpose()?);
    }
    Ok(out)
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
    let rstd_s = stats.narrow(1, 1, 1)?;
    let scale = stats.narrow(1, 2, 1)?;
    let w32 = w
        .map(|wt| if wt.dtype() == DType::F32 { Ok(wt.clone()) } else { wt.to_dtype(DType::F32) })
        .transpose()?;
    let gw = match &w32 {
        Some(wt) => du.mul(&wt.reshape([1, c, 1, 1])?)?,
        None => du.clone(),
    };
    let gw_g = gw.reshape([n * num_groups, group_size])?;
    let c2 = gw_g.mul(xh_g)?.mean(-1, true)?;
    let c1_adj = gw_g.mean(-1, true)?.sub(&xh_g.mean(-1, true)?.mul(&c2)?)?;
    let d_centered = gw_g.sub(&c1_adj.add(&xh_g.mul(&c2)?)?)?;
    let combined = rstd_s.mul(&scale)?;
    let combined_abs = combined.abs()?;
    let use_combined =
        combined_abs.ge_scalar(f32::MIN_POSITIVE)?.mul(&combined_abs.lt_scalar(f32::INFINITY)?)?;
    let dx_combined = d_centered.mul(&combined)?;
    let dx_staged = d_centered.mul(&rstd_s)?.mul(&scale)?;
    use_combined.where_cond(&dx_combined, &dx_staged)?.reshape([n, c, h, wi])
}
