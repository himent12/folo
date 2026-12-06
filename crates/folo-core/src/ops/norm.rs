//! Layer normalisation ([`Tensor::layer_norm`]), RMS normalisation ([`Tensor::rms_norm`]), and
//! group normalisation ([`Tensor::group_norm`]).

use smallvec::SmallVec;

use super::{opt_unsupported, with_views_dyn};
use crate::{DType, Error, Result, Shape, Tensor};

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
        let fused = opt_unsupported(with_views_dyn(&ts, |v| {
            b.group_norm(v[0], num_groups, wi.map(|i| v[i]), bi.map(|i| v[i]), eps)
        }))?;
        let Some((ys, ms, rs)) = fused else {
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
        let mean = Tensor::wrap(ms, Shape::new(&[ng]), op)?;
        let rstd = Tensor::wrap(rs, Shape::new(&[ng]), op)?;
        let saved: SmallVec<[_; 1]> = smallvec::smallvec![mean.saved_cell(), rstd.saved_cell()];
        let (x, w_inp, b_inp) = (self.detach(), weight.cloned(), bias.cloned());
        Ok(out.track_saved_cells(op, &ts, saved, move |g| {
            x.check_same_device(g, op)?;
            g.check_float_like(&x, op)?;
            let need_w = w_inp.as_ref().is_some_and(Tensor::requires_grad);
            let need_b = b_inp.as_ref().is_some_and(Tensor::requires_grad);
            let b = x.backend()?;
            let mut bts: SmallVec<[&Tensor; 5]> = smallvec::smallvec![&x, g, &mean, &rstd];
            let wi = w_inp.as_ref().map(|wt| {
                bts.push(wt);
                bts.len() - 1
            });
            let res = opt_unsupported(with_views_dyn(&bts, |v| {
                b.group_norm_backward(v[0], v[1], num_groups, wi.map(|i| v[i]), v[2], v[3], need_w, need_b)
            }))?;
            let Some((dxs, dws, dbs)) = res else {
                return group_norm_backward_composite(
                    &x,
                    g,
                    num_groups,
                    w_inp.as_ref(),
                    b_inp.as_ref(),
                    &mean,
                    &rstd,
                    (need_w, need_b),
                );
            };
            let mut gs: SmallVec<[Option<Tensor>; 2]> =
                smallvec::smallvec![Some(Tensor::wrap(dxs, x.shape().clone(), op)?)];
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
        let fused = opt_unsupported(with_views_dyn(&ts, |v| {
            if is_layer {
                b.layer_norm(v[0], wi.map(|i| v[i]), bi.map(|i| v[i]), eps).map(|(y, m, r)| (y, Some(m), r))
            } else {
                b.rms_norm(v[0], wi.map(|i| v[i]), eps).map(|(y, r)| (y, None, r))
            }
        }))?;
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
            g.check_float_like(&x, op)?;
            let need_w = w_inp.as_ref().is_some_and(Tensor::requires_grad);
            let need_b = b_inp.as_ref().is_some_and(Tensor::requires_grad);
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
            let res = opt_unsupported(with_views_dyn(&bts, |v| {
                if let Some(mi) = mi {
                    b.layer_norm_backward(v[0], v[1], wi.map(|i| v[i]), v[mi], v[2], need_w, need_b)
                } else {
                    b.rms_norm_backward(v[0], v[1], wi.map(|i| v[i]), v[2], need_w)
                        .map(|(dx, dw)| (dx, dw, None))
                }
            }))?;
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
    mean: &Tensor,
    rstd: &Tensor,
    (need_w, need_b): (bool, bool),
) -> Result<SmallVec<[Option<Tensor>; 2]>> {
    let (n, c, h, wi) = x.dims4()?;
    let x_dt = x.dtype();
    if n == 0 {
        let mut out: SmallVec<[Option<Tensor>; 2]> = smallvec::smallvec![Some(x.zeros_like()?)];
        if let Some(wt) = w {
            out.push(need_w.then(|| wt.zeros_like()).transpose()?);
        }
        if let Some(bt) = b {
            out.push(need_b.then(|| bt.zeros_like()).transpose()?);
        }
        return Ok(out);
    }
    let x32 = if x_dt == DType::F32 { x.clone() } else { x.to_dtype(DType::F32)? };
    let g32 = if g.dtype() == DType::F32 { g.clone() } else { g.to_dtype(DType::F32)? };
    let w32 = w
        .map(|wt| if wt.dtype() == DType::F32 { Ok(wt.clone()) } else { wt.to_dtype(DType::F32) })
        .transpose()?;
    let group_size = (c / num_groups) * h * wi;
    let m = mean.reshape([n * num_groups, 1])?;
    let r = rstd.reshape([n * num_groups, 1])?;
    let xh_g = x32.reshape([n * num_groups, group_size])?.sub(&m)?.mul(&r)?;
    let xh = xh_g.reshape([n, c, h, wi])?;
    let gw = match &w32 {
        Some(wt) => g32.mul(&wt.reshape([1, c, 1, 1])?)?,
        None => g32.clone(),
    };
    let gw_g = gw.reshape([n * num_groups, group_size])?;
    let c2 = gw_g.mul(&xh_g)?.mean(-1, true)?;
    let c1_adj = gw_g.mean(-1, true)?.sub(&xh_g.mean(-1, true)?.mul(&c2)?)?;
    let dx32 = r.mul(&gw_g.sub(&c1_adj.add(&xh_g.mul(&c2)?)?)?)?.reshape([n, c, h, wi])?;
    let dx = if x_dt == DType::F32 { dx32 } else { dx32.to_dtype(x_dt)? };
    let mut out: SmallVec<[Option<Tensor>; 2]> = smallvec::smallvec![Some(dx)];
    let sum_ch = |t: Tensor, dt: DType| -> Result<Tensor> {
        let s = t.sum([0, 2, 3], false)?;
        if dt == DType::F32 { Ok(s) } else { s.to_dtype(dt) }
    };
    if let Some(wt) = w {
        out.push(need_w.then(|| sum_ch(g32.mul(&xh)?, wt.dtype())).transpose()?);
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
        let mean = xg.mean(-1, false)?;
        let rstd = xg.sub(&mean.reshape([4, 1])?)?.square()?.mean(-1, false)?.add_scalar(1e-5)?.rsqrt()?;
        let comp =
            super::group_norm_backward_composite(&x, &go, 2, Some(&w), Some(&b), &mean, &rstd, (true, true))?;
        for (a, b_ref) in [
            (comp[0].as_ref().unwrap(), gr.get(&xl).unwrap()),
            (comp[1].as_ref().unwrap(), gr.get(&w).unwrap()),
            (comp[2].as_ref().unwrap(), gr.get(&b).unwrap()),
        ] {
            assert!(v1(a).iter().zip(v1(b_ref)).all(|(u, v)| (u - v).abs() < 1e-5));
        }

        // Empty batch composite backward returns zero grads.
        let empty_comp = super::group_norm_backward_composite(
            &Tensor::zeros([0, 6, 3, 4]),
            &Tensor::zeros([0, 6, 3, 4]),
            2,
            Some(&w),
            Some(&b),
            &Tensor::zeros([0]),
            &Tensor::zeros([0]),
            (true, true),
        )?;
        assert_eq!(empty_comp[0].as_ref().unwrap().dims(), &[0, 6, 3, 4]);
        assert_eq!(v1(empty_comp[1].as_ref().unwrap()), vec![0.0; 6]);
        assert_eq!(v1(empty_comp[2].as_ref().unwrap()), vec![0.0; 6]);
        Ok(())
    }
}
