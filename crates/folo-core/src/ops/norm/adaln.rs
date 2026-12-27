//! Fused LayerNorm + per-batch AdaLN modulation `(1 + scale) * y + shift`.

use smallvec::SmallVec;

use super::{Modulation, check_norm_args, empty_or_unused_norm_grads, modulated_norm};
use crate::ops::{cast_dtype, check_f16_or_same, to_f32_detached};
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

pub(super) fn adaln_broadcast_shape(x_dims: &[usize]) -> Shape {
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
        modulated_norm(self, [weight, bias, scale, shift], eps, Modulation::AdaLn { outer }, op)
    }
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
        super::modulated_grads(
            dx,
            du.as_ref(),
            xh.as_ref(),
            [w, b, scale, shift],
            need,
            [dsc, dsh],
            &outer_dims,
        )
    })
}
