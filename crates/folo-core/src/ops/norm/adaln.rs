//! Fused LayerNorm + per-batch AdaLN modulation `(1 + scale) * y + shift`.

use smallvec::SmallVec;

use super::{check_norm_args, opt_norm_unsupported, wrap_param_grad};
use crate::ops::with_views_dyn;
use crate::shape::DimVec;
use crate::{DType, Error, Result, Shape, Tensor};

fn is_adaln_param_shape(p_dims: &[usize], x_dims: &[usize]) -> bool {
    let (b, d) = (x_dims[0], x_dims[x_dims.len() - 1]);
    if p_dims == [b, d] {
        return true;
    }
    p_dims.len() == x_dims.len()
        && p_dims[0] == b
        && p_dims[p_dims.len() - 1] == d
        && p_dims[1..p_dims.len() - 1].iter().all(|&m| m == 1)
}

fn check_adaln_arg(x: &Tensor, param: &Tensor, op: &'static str) -> Result<()> {
    x.check_same_device(param, op)?;
    if !(x.dtype() == DType::F16 && param.dtype() == DType::F32) {
        param.check_float_like(x, op)?;
    }
    if !is_adaln_param_shape(param.dims(), x.dims()) {
        let (b, d) = (x.dims()[0], x.dims()[x.rank() - 1]);
        return Err(Error::ShapeMismatch { op, lhs: Shape::new(&[b, d]), rhs: param.shape().clone() });
    }
    Ok(())
}

fn adaln_broadcast_shape(x_dims: &[usize]) -> Shape {
    let mut dims = DimVec::from_elem(1, x_dims.len());
    dims[0] = x_dims[0];
    dims[x_dims.len() - 1] = x_dims[x_dims.len() - 1];
    Shape::new(&dims)
}

fn to_f32_detached(t: &Tensor) -> Result<Tensor> {
    let d = t.detach();
    if d.dtype() == DType::F32 { Ok(d) } else { d.to_dtype(DType::F32) }
}

impl Tensor {
    /// Fused LayerNorm over the last dimension `D` followed by per-batch AdaLN modulation
    /// `(1 + scale) * y + shift` over `[B, ..., D]` (rank >= 2, e.g. `[B, S, D]` or `[B, D]`).
    ///
    /// - `weight` and `bias`, when present, have shape `[D]`.
    /// - `scale` and `shift`, when present, have shape `[B, D]` or `[B, 1, ..., 1, D]` matching
    ///   `self`'s rank (supporting zero-copy strided `narrow` views from `AdaLNZero` / `FiLM`).
    pub fn layer_norm_adaln(
        &self,
        weight: Option<&Tensor>,
        bias: Option<&Tensor>,
        scale: Option<&Tensor>,
        shift: Option<&Tensor>,
        eps: f32,
    ) -> Result<Tensor> {
        let op = "layer_norm_adaln";
        if self.rank() < 2 {
            return Err(Error::invalid_shape(op, self.shape(), "needs rank >= 2 ([B, ..., D])"));
        }
        let (outer, d) = check_norm_args(self, weight, bias, eps, op)?;
        for p in [scale, shift].into_iter().flatten() {
            check_adaln_arg(self, p, op)?;
        }
        if scale.is_none() && shift.is_none() {
            return self.layer_norm(weight, bias, eps);
        }

        let b = self.backend()?;
        let mut ts: SmallVec<[&Tensor; 5]> = smallvec::smallvec![self];
        let wi = weight.map(|t| {
            ts.push(t);
            ts.len() - 1
        });
        let bi = bias.map(|t| {
            ts.push(t);
            ts.len() - 1
        });
        let sci = scale.map(|t| {
            ts.push(t);
            ts.len() - 1
        });
        let shi = shift.map(|t| {
            ts.push(t);
            ts.len() - 1
        });
        let fused = opt_norm_unsupported(
            self.dtype() == DType::F16,
            with_views_dyn(&ts, |v| {
                b.layer_norm_adaln(
                    v[0],
                    wi.map(|i| v[i]),
                    bi.map(|i| v[i]),
                    sci.map(|i| v[i]),
                    shi.map(|i| v[i]),
                    eps,
                )
            }),
        )?;
        let Some((ys, ss)) = fused else {
            return layer_norm_adaln_composite(self, weight, bias, scale, shift, eps);
        };
        let out = Tensor::wrap(ys, self.shape().clone(), op)?;
        if !Tensor::needs_track(&ts) {
            return Ok(out);
        }
        let stats = Tensor::wrap(ss, Shape::new(&[outer, 2]), op)?;
        let saved: SmallVec<[_; 1]> = smallvec::smallvec![stats.saved_cell()];
        let (x_inp, x) = (self.clone(), self.detach());
        let (w_inp, b_inp) = (weight.cloned(), bias.cloned());
        let (sc_inp, sh_inp) = (scale.cloned(), shift.cloned());
        Ok(out.track_saved_cells(op, &ts, saved, move |g| {
            x.check_same_device(g, op)?;
            let f32_seed_on_f16 = x.dtype() == DType::F16 && g.dtype() == DType::F32;
            if !f32_seed_on_f16 {
                g.check_float_like(&x, op)?;
            }
            let need = [
                x_inp.requires_grad(),
                w_inp.as_ref().is_some_and(Tensor::requires_grad),
                b_inp.as_ref().is_some_and(Tensor::requires_grad),
                sc_inp.as_ref().is_some_and(Tensor::requires_grad),
                sh_inp.as_ref().is_some_and(Tensor::requires_grad),
            ];
            let res = if f32_seed_on_f16 {
                None
            } else {
                let b = x.backend()?;
                let mut bts: SmallVec<[&Tensor; 7]> = smallvec::smallvec![&x, g, &stats];
                let wi = w_inp.as_ref().map(|t| {
                    bts.push(t);
                    bts.len() - 1
                });
                let bi = b_inp.as_ref().map(|t| {
                    bts.push(t);
                    bts.len() - 1
                });
                let sci = sc_inp.as_ref().map(|t| {
                    bts.push(t);
                    bts.len() - 1
                });
                let shi = sh_inp.as_ref().map(|t| {
                    bts.push(t);
                    bts.len() - 1
                });
                opt_norm_unsupported(
                    x.dtype() == DType::F16,
                    with_views_dyn(&bts, |v| {
                        b.layer_norm_adaln_backward(
                            v[0],
                            v[1],
                            wi.map(|i| v[i]),
                            bi.map(|i| v[i]),
                            sci.map(|i| v[i]),
                            shi.map(|i| v[i]),
                            v[2],
                            need,
                        )
                    }),
                )?
            };
            let Some([dxs, dws, dbs, dscs, dshs]) = res else {
                return layer_norm_adaln_backward_composite(
                    &x,
                    g,
                    w_inp.as_ref(),
                    b_inp.as_ref(),
                    sc_inp.as_ref(),
                    sh_inp.as_ref(),
                    &stats,
                    need,
                );
            };
            let dx = dxs.map(|s| Tensor::wrap(s, x.shape().clone(), op)).transpose()?;
            let mut gs: SmallVec<[Option<Tensor>; 2]> = smallvec::smallvec![dx];
            if let Some(wt) = &w_inp {
                gs.push(wrap_param_grad(dws, Shape::new(&[d]), wt.dtype(), op)?);
            }
            if let Some(bt) = &b_inp {
                gs.push(wrap_param_grad(dbs, Shape::new(&[d]), bt.dtype(), op)?);
            }
            if let Some(sct) = &sc_inp {
                gs.push(wrap_param_grad(dscs, sct.shape().clone(), sct.dtype(), op)?);
            }
            if let Some(sht) = &sh_inp {
                gs.push(wrap_param_grad(dshs, sht.shape().clone(), sht.dtype(), op)?);
            }
            Ok(gs)
        }))
    }
}

fn layer_norm_adaln_composite(
    x: &Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    scale: Option<&Tensor>,
    shift: Option<&Tensor>,
    eps: f32,
) -> Result<Tensor> {
    if x.dtype() == DType::F16 {
        let x32 = x.to_dtype(DType::F32)?;
        let w32 = weight.map(|t| t.to_dtype(DType::F32)).transpose()?;
        let b32 = bias.map(|t| t.to_dtype(DType::F32)).transpose()?;
        let sc32 = scale.map(|t| t.to_dtype(DType::F32)).transpose()?;
        let sh32 = shift.map(|t| t.to_dtype(DType::F32)).transpose()?;
        return layer_norm_adaln_composite(
            &x32,
            w32.as_ref(),
            b32.as_ref(),
            sc32.as_ref(),
            sh32.as_ref(),
            eps,
        )?
        .to_dtype(DType::F16);
    }
    let bcast = adaln_broadcast_shape(x.dims());
    let mut y = x.layer_norm(weight, bias, eps)?;
    if let Some(sc) = scale {
        let s = if sc.shape() == &bcast { sc.clone() } else { sc.reshape(&bcast)? };
        y = y.mul(&s.add_scalar(1.0)?)?;
    }
    if let Some(sh) = shift {
        let t = if sh.shape() == &bcast { sh.clone() } else { sh.reshape(&bcast)? };
        y = y.add(&t)?;
    }
    Ok(y)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn layer_norm_adaln_backward_composite(
    x: &Tensor,
    g: &Tensor,
    w: Option<&Tensor>,
    b: Option<&Tensor>,
    scale: Option<&Tensor>,
    shift: Option<&Tensor>,
    stats: &Tensor,
    need: [bool; 5],
) -> Result<SmallVec<[Option<Tensor>; 2]>> {
    let [need_x, need_w, need_b, need_sc, need_sh] = need;
    let x_dt = x.dtype();
    if x.numel() == 0 {
        let mut out: SmallVec<[Option<Tensor>; 2]> =
            smallvec::smallvec![need_x.then(|| x.zeros_like()).transpose()?];
        if let Some(wt) = w {
            out.push(need_w.then(|| wt.zeros_like()).transpose()?);
        }
        if let Some(bt) = b {
            out.push(need_b.then(|| bt.zeros_like()).transpose()?);
        }
        if let Some(sct) = scale {
            out.push(need_sc.then(|| sct.zeros_like()).transpose()?);
        }
        if let Some(sht) = shift {
            out.push(need_sh.then(|| sht.zeros_like()).transpose()?);
        }
        return Ok(out);
    }
    if !need.iter().any(|&v| v) {
        let mut out: SmallVec<[Option<Tensor>; 2]> = smallvec::smallvec![None];
        for present in [w.is_some(), b.is_some(), scale.is_some(), shift.is_some()] {
            if present {
                out.push(None);
            }
        }
        return Ok(out);
    }
    crate::with_no_grad(|| {
        let g32 = to_f32_detached(g)?;
        let w32 = w.map(to_f32_detached).transpose()?;
        let b32 = b.map(to_f32_detached).transpose()?;
        let sc32 = scale.map(to_f32_detached).transpose()?;
        let bcast = adaln_broadcast_shape(x.dims());
        let stat_shape = x.shape().with_dim(x.rank() - 1, 1);

        let need_xh = need_x || need_w || need_sc;
        let (rstd_v, xh) = if need_xh {
            let x32 = to_f32_detached(x)?;
            let mean_v = stats.narrow(1, 0, 1)?.reshape(&stat_shape)?;
            let rstd_v = stats.narrow(1, 1, 1)?.reshape(&stat_shape)?;
            let xh = x32.sub(&mean_v)?.mul(&rstd_v)?;
            (Some(rstd_v), Some(xh))
        } else {
            (None, None)
        };
        let u = if need_sc {
            let mut u = xh.as_ref().unwrap().clone();
            if let Some(wt) = &w32 {
                u = u.mul(wt)?;
            }
            if let Some(bt) = &b32 {
                u = u.add(bt)?;
            }
            Some(u)
        } else {
            None
        };
        let seq_dims: DimVec = (1..x.rank() - 1).collect();
        let sum_seq = |t: Tensor, target_shape: &Shape, dt: DType| -> Result<Tensor> {
            let s = if seq_dims.is_empty() { t } else { t.sum(&seq_dims, false)? };
            let r = if s.shape() == target_shape { s } else { s.reshape(target_shape)? };
            if dt == DType::F32 { Ok(r) } else { r.to_dtype(dt) }
        };
        let dsc = if need_sc {
            let sct = scale.unwrap();
            Some(sum_seq(g32.mul(u.as_ref().unwrap())?, sct.shape(), sct.dtype())?)
        } else {
            None
        };
        let dsh = if need_sh {
            let sht = shift.unwrap();
            Some(sum_seq(g32.clone(), sht.shape(), sht.dtype())?)
        } else {
            None
        };
        let du = if need_x || need_w || need_b {
            Some(match &sc32 {
                Some(sc) => {
                    let s = if sc.shape() == &bcast { sc.clone() } else { sc.reshape(&bcast)? };
                    g32.mul(&s.add_scalar(1.0)?)?
                }
                None => g32,
            })
        } else {
            None
        };
        let dx = if need_x {
            let du_ref = du.as_ref().unwrap();
            let xh_ref = xh.as_ref().unwrap();
            let r = rstd_v.as_ref().unwrap();
            let gw = match &w32 {
                Some(wt) => du_ref.mul(wt)?,
                None => du_ref.clone(),
            };
            let c2 = gw.mul(xh_ref)?.mean(-1, true)?;
            let c1_adj = gw.mean(-1, true)?.sub(&xh_ref.mean(-1, true)?.mul(&c2)?)?;
            let dx32 = r.mul(&gw.sub(&c1_adj.add(&xh_ref.mul(&c2)?)?)?)?;
            Some(if x_dt == DType::F32 { dx32 } else { dx32.to_dtype(x_dt)? })
        } else {
            None
        };
        let outer_dims: DimVec = (0..x.rank() - 1).collect();
        let sum_outer = |t: Tensor, dt: DType| -> Result<Tensor> {
            let s = t.sum(&outer_dims, false)?;
            if dt == DType::F32 { Ok(s) } else { s.to_dtype(dt) }
        };
        let mut out: SmallVec<[Option<Tensor>; 2]> = smallvec::smallvec![dx];
        if let Some(wt) = w {
            out.push(
                need_w
                    .then(|| sum_outer(du.as_ref().unwrap().mul(xh.as_ref().unwrap())?, wt.dtype()))
                    .transpose()?,
            );
        }
        if let Some(bt) = b {
            out.push(need_b.then(|| sum_outer(du.as_ref().unwrap().clone(), bt.dtype())).transpose()?);
        }
        if scale.is_some() {
            out.push(dsc);
        }
        if shift.is_some() {
            out.push(dsh);
        }
        Ok(out)
    })
}
