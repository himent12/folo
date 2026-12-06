//! Layer normalisation ([`Tensor::layer_norm`]), RMS normalisation ([`Tensor::rms_norm`]), and
//! group normalisation ([`Tensor::group_norm`]).

use smallvec::SmallVec;

use super::with_views_dyn;
use crate::{DType, Error, Result, Shape, Tensor};

/// Maps `NotSupported` (and, for already-validated `F16` calls, `UnsupportedDType`/`DTypeMismatch` from
/// backends whose norm hooks only implement `F32`) to `Ok(None)` so the caller falls back cleanly.
fn opt_norm_unsupported<T>(f16: bool, r: Result<T>) -> Result<Option<T>> {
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
        self.check_float(op)?;
        if self.rank() != 4 {
            return Err(Error::invalid_shape(op, self.shape(), "expected NCHW (rank 4)"));
        }
        let d = self.dims();
        let (n, c, h, w) = (d[0], d[1], d[2], d[3]);
        if num_groups == 0 {
            return Err(Error::invalid_arg(op, "num_groups must be positive"));
        }
        if c == 0 {
            return Err(Error::invalid_shape(op, self.shape(), "channel dimension must be non-zero"));
        }
        if !c.is_multiple_of(num_groups) {
            return Err(Error::invalid_arg(
                op,
                format!("channels {c} must be divisible by num_groups {num_groups}"),
            ));
        }
        if h == 0 || w == 0 {
            return Err(Error::invalid_shape(op, self.shape(), "spatial dimensions must be non-zero"));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(Error::invalid_arg(op, format!("eps must be finite and >= 0 (got {eps})")));
        }
        for param in [weight, bias].into_iter().flatten() {
            self.check_same_device(param, op)?;
            if !(self.dtype() == DType::F16 && param.dtype() == DType::F32) {
                param.check_float_like(self, op)?;
            }
            if param.dims() != [c] {
                return Err(Error::ShapeMismatch { op, lhs: Shape::new(&[c]), rhs: param.shape().clone() });
            }
        }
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
                gs.push(wrap_param_grad(dws, c, wt.dtype(), op)?);
            }
            if let Some(bt) = &b_inp {
                gs.push(wrap_param_grad(dbs, c, bt.dtype(), op)?);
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
                gs.push(wrap_param_grad(dws, d, wt.dtype(), op)?);
            }
            if let Some(bt) = &b_inp {
                gs.push(wrap_param_grad(dbs, d, bt.dtype(), op)?);
            }
            Ok(gs)
        }))
    }
}

fn wrap_param_grad(
    s: Option<crate::Storage>,
    len: usize,
    target_dtype: DType,
    op: &'static str,
) -> Result<Option<Tensor>> {
    s.map(|s| {
        let t = Tensor::wrap(s, Shape::new(&[len]), op)?;
        if t.dtype() == target_dtype { Ok(t) } else { t.to_dtype(target_dtype) }
    })
    .transpose()
}

fn scaled_normalize(u: &Tensor, eps: f32) -> Result<Tensor> {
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
fn group_norm_backward_composite(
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
        let rstd_s = stats.narrow(1, 1, 1)?;
        let scale = stats.narrow(1, 2, 1)?;
        let w32 = w
            .map(|wt| if wt.dtype() == DType::F32 { Ok(wt.clone()) } else { wt.to_dtype(DType::F32) })
            .transpose()?;
        let gw = match &w32 {
            Some(wt) => g32.mul(&wt.reshape([1, c, 1, 1])?)?,
            None => g32.clone(),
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
        let dx32 = use_combined.where_cond(&dx_combined, &dx_staged)?.reshape([n, c, h, wi])?;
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

#[cfg(test)]
mod tests {
    use crate::backend::{Backend, View};
    use crate::cpu::CpuBackend;
    use crate::rng::Rng;
    use crate::{CpuStorage, DType, Error, Layout, Result, Storage, Tensor};

    fn v1(t: &Tensor) -> Vec<f32> {
        t.to_vec::<f32>().unwrap()
    }

    #[test]
    fn norm_validation_aliasing_composite_and_edge_cases() -> Result<()> {
        let (s, x, bad_w, z) = (
            Tensor::scalar(1.0),
            Tensor::randn([2, 6], 0.0, 1.0, &mut Rng::seed(101)),
            Tensor::ones([5]),
            Tensor::zeros([2, 0]),
        );
        assert!(s.layer_norm(None, None, 1e-5).is_err() && s.rms_norm(None, 1e-5).is_err());
        assert!(
            x.layer_norm(None, None, -1e-5).is_err()
                && x.layer_norm(None, None, f32::NAN).is_err()
                && x.rms_norm(None, f32::INFINITY).is_err()
        );
        assert!(
            x.layer_norm(Some(&bad_w), None, 1e-5).is_err()
                && x.layer_norm(None, Some(&bad_w), 1e-5).is_err()
                && x.rms_norm(Some(&bad_w), 1e-5).is_err()
        );
        assert!(z.layer_norm(None, None, 1e-5).is_err() && z.rms_norm(None, 1e-5).is_err());

        let (empty, w, b) = (
            Tensor::zeros([0, 6]).requires_grad_(),
            Tensor::ones([6]).requires_grad_(),
            Tensor::zeros([6]).requires_grad_(),
        );
        let y = empty.layer_norm(Some(&w), Some(&b), 1e-5)?;
        let g = y.backward_with(&Tensor::zeros([0, 6]))?;
        assert_eq!(
            (y.dims(), v1(g.get(&w).unwrap()), v1(g.get(&b).unwrap())),
            (&[0, 6][..], vec![0.0; 6], vec![0.0; 6])
        );

        let v = Tensor::from_slice(&[1.0f32, 2., 3., 4.], [4])?.requires_grad_();
        assert_eq!(
            v.layer_norm(Some(&v), Some(&v), 1e-5)?.sum_all()?.backward()?.get(&v).unwrap().dims(),
            &[4]
        );
        assert_eq!(v.rms_norm(Some(&v), 1e-5)?.sum_all()?.backward()?.get(&v).unwrap().dims(), &[4]);

        let mut rng = Rng::seed(102);
        let x = Tensor::randn([4, 3, 19], 0.2, 1.5, &mut rng);
        let (w, b, eps) =
            (Tensor::randn([19], 1.0, 0.3, &mut rng), Tensor::randn([19], 0.0, 0.2, &mut rng), 1e-5);
        let diff = x.sub(&x.mean(-1, true)?)?;
        let ref_ln = diff.mul(&diff.square()?.mean(-1, true)?.add_scalar(eps)?.rsqrt()?)?.mul(&w)?.add(&b)?;
        let ref_rms = x.mul(&x.square()?.mean(-1, true)?.add_scalar(eps)?.rsqrt()?)?.mul(&w)?;
        assert!(
            v1(&x.layer_norm(Some(&w), Some(&b), eps)?)
                .iter()
                .zip(v1(&ref_ln))
                .all(|(a, b)| (a - b).abs() < 1e-5)
        );
        assert!(v1(&x.rms_norm(Some(&w), eps)?).iter().zip(v1(&ref_rms)).all(|(a, b)| (a - b).abs() < 1e-5));

        let x8 = Storage::Cpu(CpuStorage::F32(vec![1.0; 8]));
        let (w1, s1) = (Storage::Cpu(CpuStorage::F32(vec![1.0])), Storage::Cpu(CpuStorage::F32(vec![1.0])));
        let (lx8, lw1, ls1) = (Layout::contiguous([8]), Layout::contiguous([1]), Layout::contiguous([1]));
        let (vx, vw, vs) = (View::new(&x8, &lx8), View::new(&w1, &lw1), View::new(&s1, &ls1));
        assert!(
            CpuBackend.rms_norm(vx, Some(vw), 1e-5).is_err()
                && CpuBackend.layer_norm(vx, Some(vw), None, 1e-5).is_err()
        );
        assert!(CpuBackend.rms_norm_backward(vx, vw, None, vs, false).is_err());

        let (x, w, b) = (
            Tensor::randn([3, 8], 0.0, 1.0, &mut Rng::seed(103)).requires_grad_(),
            Tensor::ones([8]),
            Tensor::zeros([8]),
        );
        let (y_ln, y_rms) = (x.layer_norm(Some(&w), Some(&b), 1e-5)?, x.rms_norm(Some(&w), 1e-5)?);
        w.set_requires_grad(true);
        b.set_requires_grad(true);
        let g_ln = y_ln.sum_all()?.backward()?;
        assert!(
            g_ln.get(&w).is_some()
                && g_ln.get(&b).is_some()
                && y_rms.sum_all()?.backward()?.get(&w).is_some()
        );

        let big = Tensor::from_slice(&[100_000_000.0f32, 100_000_008.0], [2])?.requires_grad_();
        assert_eq!(v1(big.var(0, false, false)?.backward()?.get(&big).unwrap()), [-4.0, 4.0]);
        let dx = v1(big.layer_norm(None, None, 0.0)?.sum_all()?.backward()?.get(&big).unwrap());
        assert!((dx[0] + dx[1]).abs() < 1e-6 && (dx[0] - 0.088_388_35).abs() < 1e-5, "{dx:?}");
        for val in [1e20f32, 1e-23] {
            let t1 = Tensor::from_slice(&[val], [1])?;
            assert!((t1.rms_norm(None, 0.0)?.item::<f32>()? - 1.0).abs() < 1e-6);
            assert!((super::scaled_normalize(&t1, 0.0)?.item::<f32>()? - 1.0).abs() < 1e-6);
            let t2 = v1(&Tensor::from_slice(&[val, -val], [2])?.layer_norm(None, None, 0.0)?);
            assert!((t2[0] - 1.0).abs() < 1e-6 && (t2[1] + 1.0).abs() < 1e-6);
        }

        let (xf32, wf32) = (Tensor::ones([2, 4]), Tensor::ones([4]));
        let (xf16, wf16, bf16) = (
            xf32.to_dtype(DType::F16)?,
            wf32.to_dtype(DType::F16)?,
            Tensor::zeros([4]).to_dtype(DType::F16)?,
        );
        for r in [
            xf32.layer_norm(Some(&wf16), None, 1e-5),
            xf32.layer_norm(None, Some(&bf16), 1e-5),
            xf32.rms_norm(Some(&wf16), 1e-5),
            xf16.layer_norm(Some(&wf32), None, 1e-5),
            xf16.rms_norm(Some(&wf32), 1e-5),
        ] {
            assert!(matches!(r, Err(Error::DTypeMismatch { .. })));
        }
        Ok(())
    }

    #[test]
    fn group_norm_validation_empty_batch_and_composite_backward() -> Result<()> {
        let mut rng = Rng::seed(201);
        let x = Tensor::randn([2, 6, 3, 4], 0.1, 1.2, &mut rng);
        let bad_w = Tensor::ones([5]);
        assert!(Tensor::zeros([2, 6, 3]).group_norm(2, None, None, 1e-5).is_err());
        assert!(x.group_norm(0, None, None, 1e-5).is_err());
        assert!(x.group_norm(4, None, None, 1e-5).is_err());
        assert!(Tensor::zeros([2, 0, 3, 4]).group_norm(1, None, None, 1e-5).is_err());
        assert!(Tensor::zeros([2, 6, 0, 4]).group_norm(2, None, None, 1e-5).is_err());
        assert!(x.group_norm(2, None, None, -1e-5).is_err());
        assert!(x.group_norm(2, None, None, f32::NAN).is_err());
        assert!(x.group_norm(2, Some(&bad_w), None, 1e-5).is_err());
        assert!(x.group_norm(2, None, Some(&bad_w), 1e-5).is_err());
        assert!(matches!(
            x.group_norm(2, Some(&Tensor::ones([6]).to_dtype(DType::F16)?), None, 1e-5),
            Err(Error::DTypeMismatch { .. })
        ));

        // Empty batch forward + backward produces zero gradients for weight and bias.
        let (empty, w, b) = (
            Tensor::zeros([0, 6, 3, 4]).requires_grad_(),
            Tensor::ones([6]).requires_grad_(),
            Tensor::zeros([6]).requires_grad_(),
        );
        let y = empty.group_norm(2, Some(&w), Some(&b), 1e-5)?;
        let g = y.backward_with(&Tensor::zeros([0, 6, 3, 4]))?;
        assert_eq!(
            (y.dims(), v1(g.get(&w).unwrap()), v1(g.get(&b).unwrap())),
            (&[0, 6, 3, 4][..], vec![0.0; 6], vec![0.0; 6])
        );

        // Composite backward fallback agrees with autograd through the composite forward.
        let (w, b, go) = (
            Tensor::randn([6], 1.0, 0.3, &mut rng).requires_grad_(),
            Tensor::randn([6], 0.0, 0.2, &mut rng).requires_grad_(),
            Tensor::randn([2, 6, 3, 4], 0.0, 1.0, &mut rng),
        );
        let xl = x.detach().requires_grad_();
        let gr = xl.group_norm(2, Some(&w), Some(&b), 1e-5)?.backward_with(&go)?;
        let xg = x.reshape([4, 36])?;
        let mean = xg.mean(-1, false)?.reshape([4, 1])?;
        let rstd = xg.sub(&mean)?.square()?.mean(-1, false)?.add_scalar(1e-5)?.rsqrt()?.reshape([4, 1])?;
        let stats = Tensor::cat(&[&mean, &rstd, &Tensor::ones([4, 1])], 1)?;
        let comp =
            super::group_norm_backward_composite(&x, &go, 2, Some(&w), Some(&b), &stats, (true, true, true))?;
        for (a, b_ref) in [
            (comp[0].as_ref().unwrap(), gr.get(&xl).unwrap()),
            (comp[1].as_ref().unwrap(), gr.get(&w).unwrap()),
            (comp[2].as_ref().unwrap(), gr.get(&b).unwrap()),
        ] {
            assert!(v1(a).iter().zip(v1(b_ref)).all(|(u, v)| (u - v).abs() < 1e-5));
        }

        // Affine-only composite backward (`need_x = false`) omits `dx` while matching `dw`/`db`.
        let comp_affine = super::group_norm_backward_composite(
            &x,
            &go,
            2,
            Some(&w),
            Some(&b),
            &stats,
            (false, true, true),
        )?;
        assert!(comp_affine[0].is_none());
        assert!(
            v1(comp_affine[1].as_ref().unwrap())
                .iter()
                .zip(v1(gr.get(&w).unwrap()))
                .all(|(u, v)| (u - v).abs() < 1e-5)
        );
        assert!(
            v1(comp_affine[2].as_ref().unwrap())
                .iter()
                .zip(v1(gr.get(&b).unwrap()))
                .all(|(u, v)| (u - v).abs() < 1e-5)
        );

        // Empty batch composite backward returns zero grads.
        let empty_comp = super::group_norm_backward_composite(
            &Tensor::zeros([0, 6, 3, 4]),
            &Tensor::zeros([0, 6, 3, 4]),
            2,
            Some(&w),
            Some(&b),
            &Tensor::zeros([0, 3]),
            (true, true, true),
        )?;
        assert_eq!(empty_comp[0].as_ref().unwrap().dims(), &[0, 6, 3, 4]);
        assert_eq!(v1(empty_comp[1].as_ref().unwrap()), vec![0.0; 6]);
        assert_eq!(v1(empty_comp[2].as_ref().unwrap()), vec![0.0; 6]);
        Ok(())
    }

    #[test]
    fn f16_backend_with_f32_only_norm_hooks_falls_back_cleanly() -> Result<()> {
        use std::sync::Arc;

        use crate::backend::{BinaryOp, ReduceOp, UnaryOp, register_backend};
        use crate::{Device, DeviceStorage};

        /// Stub backend claiming F16 compute while its norm hooks reject F16 (like a downstream F32-only norm backend).
        struct F32NormOnlyBackend(Device);
        impl F32NormOnlyBackend {
            fn wrap(&self, s: Storage) -> Storage {
                let Storage::Cpu(c) = s else { unreachable!() };
                Storage::Device(DeviceStorage::new(self.0, c.dtype(), c.len(), c))
            }
            fn unwrap(&self, s: &Storage) -> Storage {
                match s {
                    Storage::Device(d) => Storage::Cpu(d.downcast_ref::<CpuStorage>().unwrap().clone()),
                    Storage::Cpu(c) => Storage::Cpu(c.clone()),
                }
            }
        }
        impl Backend for F32NormOnlyBackend {
            fn name(&self) -> &'static str {
                "f32-norm-only"
            }
            fn computes_f16(&self) -> bool {
                true
            }
            fn full(&self, _d: Device, dtype: DType, len: usize, value: f64) -> Result<Storage> {
                Ok(self.wrap(CpuBackend.full(Device::Cpu, dtype, len, value)?))
            }
            fn alloc_uninit(&self, _d: Device, dtype: DType, len: usize) -> Result<Storage> {
                Ok(self.wrap(CpuBackend.alloc_uninit(Device::Cpu, dtype, len)?))
            }
            fn upload(&self, _d: Device, data: &CpuStorage) -> Result<Storage> {
                Ok(self.wrap(Storage::Cpu(data.clone())))
            }
            fn download(&self, src: View<'_>) -> Result<CpuStorage> {
                let s = self.unwrap(src.storage);
                CpuBackend.download(View::new(&s, src.layout))
            }
            fn copy_strided(&self, src: View<'_>) -> Result<Storage> {
                let s = self.unwrap(src.storage);
                Ok(self.wrap(CpuBackend.copy_strided(View::new(&s, src.layout))?))
            }
            fn copy_into(&self, dst: &mut Storage, dst_layout: &Layout, src: View<'_>) -> Result<()> {
                let mut ds = self.unwrap(dst);
                let ss = self.unwrap(src.storage);
                CpuBackend.copy_into(&mut ds, dst_layout, View::new(&ss, src.layout))?;
                *dst = self.wrap(ds);
                Ok(())
            }
            fn cast(&self, src: View<'_>, dtype: DType) -> Result<Storage> {
                let s = self.unwrap(src.storage);
                Ok(self.wrap(CpuBackend.cast(View::new(&s, src.layout), dtype)?))
            }
            fn unary(&self, op: UnaryOp, x: View<'_>) -> Result<Storage> {
                let s = self.unwrap(x.storage);
                Ok(self.wrap(CpuBackend.unary(op, View::new(&s, x.layout))?))
            }
            fn unary_backward(&self, op: UnaryOp, x: View<'_>, grad: View<'_>) -> Result<Storage> {
                let (xs, gs) = (self.unwrap(x.storage), self.unwrap(grad.storage));
                Ok(self.wrap(CpuBackend.unary_backward(
                    op,
                    View::new(&xs, x.layout),
                    View::new(&gs, grad.layout),
                )?))
            }
            fn binary(&self, op: BinaryOp, a: View<'_>, b: View<'_>) -> Result<Storage> {
                let (as_, bs) = (self.unwrap(a.storage), self.unwrap(b.storage));
                Ok(self.wrap(CpuBackend.binary(op, View::new(&as_, a.layout), View::new(&bs, b.layout))?))
            }
            fn reduce(&self, op: ReduceOp, x: View<'_>, dim: usize) -> Result<Storage> {
                let s = self.unwrap(x.storage);
                Ok(self.wrap(CpuBackend.reduce(op, View::new(&s, x.layout), dim)?))
            }
            fn layer_norm(
                &self,
                x: View<'_>,
                w: Option<View<'_>>,
                b: Option<View<'_>>,
                eps: f32,
            ) -> Result<(Storage, Storage, Storage)> {
                if x.storage.dtype() != DType::F32 {
                    return Err(Error::UnsupportedDType { op: "layer_norm", dtype: x.storage.dtype() });
                }
                let xs = self.unwrap(x.storage);
                let ws = w.map(|v| (self.unwrap(v.storage), v.layout));
                let bs = b.map(|v| (self.unwrap(v.storage), v.layout));
                let (y, m, r) = CpuBackend.layer_norm(
                    View::new(&xs, x.layout),
                    ws.as_ref().map(|(s, l)| View::new(s, l)),
                    bs.as_ref().map(|(s, l)| View::new(s, l)),
                    eps,
                )?;
                Ok((self.wrap(y), self.wrap(m), self.wrap(r)))
            }
            fn layer_norm_backward(
                &self,
                x: View<'_>,
                grad: View<'_>,
                w: Option<View<'_>>,
                mean: View<'_>,
                rstd: View<'_>,
                need_w: bool,
                need_b: bool,
            ) -> Result<(Storage, Option<Storage>, Option<Storage>)> {
                if x.storage.dtype() != DType::F32 {
                    return Err(Error::UnsupportedDType {
                        op: "layer_norm_backward",
                        dtype: x.storage.dtype(),
                    });
                }
                let (xs, gs, ms, rs) = (
                    self.unwrap(x.storage),
                    self.unwrap(grad.storage),
                    self.unwrap(mean.storage),
                    self.unwrap(rstd.storage),
                );
                let ws = w.map(|v| (self.unwrap(v.storage), v.layout));
                let (dx, dw, db) = CpuBackend.layer_norm_backward(
                    View::new(&xs, x.layout),
                    View::new(&gs, grad.layout),
                    ws.as_ref().map(|(s, l)| View::new(s, l)),
                    View::new(&ms, mean.layout),
                    View::new(&rs, rstd.layout),
                    need_w,
                    need_b,
                )?;
                Ok((self.wrap(dx), dw.map(|s| self.wrap(s)), db.map(|s| self.wrap(s))))
            }
            fn rms_norm(&self, x: View<'_>, w: Option<View<'_>>, eps: f32) -> Result<(Storage, Storage)> {
                if x.storage.dtype() != DType::F32 {
                    return Err(Error::DTypeMismatch {
                        op: "rms_norm",
                        expected: DType::F32,
                        got: x.storage.dtype(),
                    });
                }
                let xs = self.unwrap(x.storage);
                let ws = w.map(|v| (self.unwrap(v.storage), v.layout));
                let (y, r) = CpuBackend.rms_norm(
                    View::new(&xs, x.layout),
                    ws.as_ref().map(|(s, l)| View::new(s, l)),
                    eps,
                )?;
                Ok((self.wrap(y), self.wrap(r)))
            }
            fn rms_norm_backward(
                &self,
                x: View<'_>,
                grad: View<'_>,
                w: Option<View<'_>>,
                rstd: View<'_>,
                need_w: bool,
            ) -> Result<(Storage, Option<Storage>)> {
                if x.storage.dtype() != DType::F32 {
                    return Err(Error::DTypeMismatch {
                        op: "rms_norm_backward",
                        expected: DType::F32,
                        got: x.storage.dtype(),
                    });
                }
                let (xs, gs, rs) =
                    (self.unwrap(x.storage), self.unwrap(grad.storage), self.unwrap(rstd.storage));
                let ws = w.map(|v| (self.unwrap(v.storage), v.layout));
                let (dx, dw) = CpuBackend.rms_norm_backward(
                    View::new(&xs, x.layout),
                    View::new(&gs, grad.layout),
                    ws.as_ref().map(|(s, l)| View::new(s, l)),
                    View::new(&rs, rstd.layout),
                    need_w,
                )?;
                Ok((self.wrap(dx), dw.map(|s| self.wrap(s))))
            }
            fn group_norm(
                &self,
                x: View<'_>,
                _num_groups: usize,
                _w: Option<View<'_>>,
                _b: Option<View<'_>>,
                _eps: f32,
            ) -> Result<(Storage, Storage)> {
                if x.storage.dtype() != DType::F32 {
                    return Err(Error::UnsupportedDType { op: "group_norm", dtype: x.storage.dtype() });
                }
                Err(Error::NotSupported { op: "group_norm", backend: self.name() })
            }
        }

        let dev = Device::Gpu(47);
        register_backend(dev, Arc::new(F32NormOnlyBackend(dev)))?;
        let mut rng = Rng::seed(205);
        let x2 = Tensor::randn([2, 6], 0.0, 1.0, &mut rng).to_dtype(DType::F16)?.to_dtype(DType::F32)?;
        let w2 = Tensor::randn([6], 1.0, 0.2, &mut rng);
        let b2 = Tensor::randn([6], 0.0, 0.2, &mut rng);
        let g2 = Tensor::randn([2, 6], 0.0, 1.0, &mut rng);

        let lift = |t: &Tensor, dt: DType| -> Result<Tensor> {
            Ok(t.to_device(dev)?.to_dtype(dt)?.detach().requires_grad_())
        };
        let (x_ln, w_ln, b_ln) = (lift(&x2, DType::F16)?, lift(&w2, DType::F32)?, lift(&b2, DType::F32)?);
        let y_ln = x_ln.layer_norm(Some(&w_ln), Some(&b_ln), 1e-5)?;
        assert_eq!(y_ln.dtype(), DType::F16);
        let ref_ln = x2.layer_norm(Some(&w2), Some(&b2), 1e-5)?;
        assert!(v1(&y_ln.to_dtype(DType::F32)?).iter().zip(v1(&ref_ln)).all(|(a, b)| (a - b).abs() < 3e-3));
        let gr_ln = y_ln.backward_with(&g2.to_device(dev)?.to_dtype(DType::F16)?)?;
        assert_eq!(
            (
                gr_ln.get(&x_ln).unwrap().dtype(),
                gr_ln.get(&w_ln).unwrap().dtype(),
                gr_ln.get(&b_ln).unwrap().dtype()
            ),
            (DType::F16, DType::F32, DType::F32)
        );

        let (x_r, w_r) = (lift(&x2, DType::F16)?, lift(&w2, DType::F32)?);
        let y_r = x_r.rms_norm(Some(&w_r), 1e-5)?;
        assert_eq!(y_r.dtype(), DType::F16);
        let ref_r = x2.rms_norm(Some(&w2), 1e-5)?;
        assert!(v1(&y_r.to_dtype(DType::F32)?).iter().zip(v1(&ref_r)).all(|(a, b)| (a - b).abs() < 3e-3));
        let gr_r = y_r.backward_with(&g2.to_device(dev)?.to_dtype(DType::F16)?)?;
        assert_eq!(
            (gr_r.get(&x_r).unwrap().dtype(), gr_r.get(&w_r).unwrap().dtype()),
            (DType::F16, DType::F32)
        );

        let x4 =
            Tensor::randn([2, 6, 2, 2], 0.0, 1.0, &mut rng).to_dtype(DType::F16)?.to_dtype(DType::F32)?;
        let g4 = Tensor::randn([2, 6, 2, 2], 0.0, 1.0, &mut rng);
        let (x_g, w_g, b_g) = (lift(&x4, DType::F16)?, lift(&w2, DType::F32)?, lift(&b2, DType::F32)?);
        let y_g = x_g.group_norm(2, Some(&w_g), Some(&b_g), 1e-5)?;
        assert_eq!(y_g.dtype(), DType::F16);
        let ref_g = x4.group_norm(2, Some(&w2), Some(&b2), 1e-5)?;
        assert!(v1(&y_g.to_dtype(DType::F32)?).iter().zip(v1(&ref_g)).all(|(a, b)| (a - b).abs() < 3e-3));
        let gr_g = y_g.backward_with(&g4.to_device(dev)?.to_dtype(DType::F16)?)?;
        assert_eq!(
            (
                gr_g.get(&x_g).unwrap().dtype(),
                gr_g.get(&w_g).unwrap().dtype(),
                gr_g.get(&b_g).unwrap().dtype()
            ),
            (DType::F16, DType::F32, DType::F32)
        );
        Ok(())
    }
}
