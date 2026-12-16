//! Fused LayerNorm + per-batch AdaLN modulation `(1 + scale) * y + shift`.

use smallvec::SmallVec;

use super::{check_norm_args, empty_or_unused_norm_grads, wrap_norm_grads};
use crate::ops::{
    cast_dtype, check_bwd_grad_f16, check_f16_or_same, opt_unsupported_f16, push_opt, to_f32_detached,
    with_views_dyn,
};
use crate::shape::DimVec;
use crate::{DType, Error, Result, Shape, Tensor};

fn check_adaln_arg(x: &Tensor, param: &Tensor, op: &'static str) -> Result<()> {
    check_f16_or_same(x, param, op)?;
    let (p_dims, x_dims) = (param.dims(), x.dims());
    let (b, d) = (x_dims[0], x_dims[x_dims.len() - 1]);
    let ok = p_dims == [b, d]
        || (p_dims.len() == x_dims.len()
            && p_dims[0] == b
            && p_dims[p_dims.len() - 1] == d
            && p_dims[1..p_dims.len() - 1].iter().all(|&m| m == 1));
    if !ok {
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
        let (outer, _d) = check_norm_args(self, weight, bias, eps, op)?;
        for p in [scale, shift].into_iter().flatten() {
            check_adaln_arg(self, p, op)?;
        }
        if scale.is_none() && shift.is_none() {
            return self.layer_norm(weight, bias, eps);
        }

        #[cfg(not(target_arch = "wasm32"))]
        if let (None, None, Some(s), Some(t)) = (weight, bias, scale, shift)
            && let Some(y) = crate::cpu::conditioned::adaln(self, s, t, eps)?
        {
            return Ok(y);
        }
        let b = self.backend()?;
        let mut ts: SmallVec<[&Tensor; 5]> = smallvec::smallvec![self];
        let (wi, bi, sci, shi) = (
            push_opt(&mut ts, weight),
            push_opt(&mut ts, bias),
            push_opt(&mut ts, scale),
            push_opt(&mut ts, shift),
        );
        let fused = opt_unsupported_f16(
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
        let (w_inp, b_inp, sc_inp, sh_inp) = (weight.cloned(), bias.cloned(), scale.cloned(), shift.cloned());
        Ok(out.track_saved_cells(op, &ts, saved, move |g| {
            let f32_on_f16 = check_bwd_grad_f16(&x, g, op)?;
            let need = [
                x_inp.requires_grad(),
                w_inp.as_ref().is_some_and(Tensor::requires_grad),
                b_inp.as_ref().is_some_and(Tensor::requires_grad),
                sc_inp.as_ref().is_some_and(Tensor::requires_grad),
                sh_inp.as_ref().is_some_and(Tensor::requires_grad),
            ];
            let res = if f32_on_f16 {
                None
            } else {
                let b = x.backend()?;
                let mut bts: SmallVec<[&Tensor; 7]> = smallvec::smallvec![&x, g, &stats];
                let (wi, bi, sci, shi) = (
                    push_opt(&mut bts, w_inp.as_ref()),
                    push_opt(&mut bts, b_inp.as_ref()),
                    push_opt(&mut bts, sc_inp.as_ref()),
                    push_opt(&mut bts, sh_inp.as_ref()),
                );
                opt_unsupported_f16(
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
            wrap_norm_grads(
                dxs,
                x.shape(),
                [
                    (w_inp.as_ref(), dws),
                    (b_inp.as_ref(), dbs),
                    (sc_inp.as_ref(), dscs),
                    (sh_inp.as_ref(), dshs),
                ],
                op,
            )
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
        let (x32, w32, b32, sc32, sh32) = (
            x.to_dtype(DType::F32)?,
            weight.map(|t| t.to_dtype(DType::F32)).transpose()?,
            bias.map(|t| t.to_dtype(DType::F32)).transpose()?,
            scale.map(|t| t.to_dtype(DType::F32)).transpose()?,
            shift.map(|t| t.to_dtype(DType::F32)).transpose()?,
        );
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
    if let Some(early) = empty_or_unused_norm_grads(x, &[w, b, scale, shift], &need, x.numel() == 0)? {
        return Ok(early);
    }
    let [need_x, need_w, need_b, need_sc, need_sh] = need;
    crate::with_no_grad(|| {
        let g32 = to_f32_detached(g)?;
        let (w32, b32, sc32) = (
            w.map(to_f32_detached).transpose()?,
            b.map(to_f32_detached).transpose()?,
            scale.map(to_f32_detached).transpose()?,
        );
        let (bcast, stat_shape) = (adaln_broadcast_shape(x.dims()), x.shape().with_dim(x.rank() - 1, 1));
        let (rstd_v, xh) = if need_x || need_w || need_sc {
            let x32 = to_f32_detached(x)?;
            let mean_v = stats.narrow(1, 0, 1)?.reshape(&stat_shape)?;
            let rstd_v = stats.narrow(1, 1, 1)?.reshape(&stat_shape)?;
            let xh = x32.sub(&mean_v)?.mul(&rstd_v)?;
            (Some(rstd_v), Some(xh))
        } else {
            (None, None)
        };
        let u = need_sc
            .then(|| -> Result<Tensor> {
                let mut u = xh.as_ref().unwrap().clone();
                if let Some(wt) = &w32 {
                    u = u.mul(wt)?;
                }
                if let Some(bt) = &b32 {
                    u = u.add(bt)?;
                }
                Ok(u)
            })
            .transpose()?;
        let seq_dims: DimVec = (1..x.rank() - 1).collect();
        let sum_seq = |t: Tensor, target_shape: &Shape, dt: DType| -> Result<Tensor> {
            let s = if seq_dims.is_empty() { t } else { t.sum(&seq_dims, false)? };
            cast_dtype(if s.shape() == target_shape { s } else { s.reshape(target_shape)? }, dt)
        };
        let dsc = need_sc
            .then(|| {
                let sct = scale.unwrap();
                sum_seq(g32.mul(u.as_ref().unwrap())?, sct.shape(), sct.dtype())
            })
            .transpose()?;
        let dsh = need_sh
            .then(|| {
                let sht = shift.unwrap();
                sum_seq(g32.clone(), sht.shape(), sht.dtype())
            })
            .transpose()?;
        let du = (need_x || need_w || need_b)
            .then(|| match &sc32 {
                Some(sc) => {
                    let s = if sc.shape() == &bcast { sc.clone() } else { sc.reshape(&bcast)? };
                    g32.mul(&s.add_scalar(1.0)?)
                }
                None => Ok(g32),
            })
            .transpose()?;
        let dx = need_x
            .then(|| -> Result<Tensor> {
                let (du_r, xh_r, r) = (du.as_ref().unwrap(), xh.as_ref().unwrap(), rstd_v.as_ref().unwrap());
                let gw = match &w32 {
                    Some(wt) => du_r.mul(wt)?,
                    None => du_r.clone(),
                };
                let c2 = gw.mul(xh_r)?.mean(-1, true)?;
                let c1_adj = gw.mean(-1, true)?.sub(&xh_r.mean(-1, true)?.mul(&c2)?)?;
                cast_dtype(r.mul(&gw.sub(&c1_adj.add(&xh_r.mul(&c2)?)?)?)?, x.dtype())
            })
            .transpose()?;
        let outer_dims: DimVec = (0..x.rank() - 1).collect();
        let mut out: SmallVec<[Option<Tensor>; 2]> = smallvec::smallvec![dx];
        if let Some(wt) = w {
            out.push(
                need_w
                    .then(|| {
                        cast_dtype(
                            du.as_ref().unwrap().mul(xh.as_ref().unwrap())?.sum(&outer_dims, false)?,
                            wt.dtype(),
                        )
                    })
                    .transpose()?,
            );
        }
        if let Some(bt) = b {
            out.push(
                need_b
                    .then(|| cast_dtype(du.as_ref().unwrap().sum(&outer_dims, false)?, bt.dtype()))
                    .transpose()?,
            );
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
