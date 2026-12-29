//! Fused GroupNorm + optional FiLM `(1 + scale) * y + shift` + activation (`None` / `Gelu` / `Silu`).

use smallvec::SmallVec;

use super::{Modulation, check_group_norm_base, empty_or_unused_norm_grads, gn_dx_from_du, modulated_norm};
use crate::backend::{NormAct, UnaryOp};
use crate::ops::{cast_dtype, check_f16_or_same, to_f32_detached, with_views_of};
use crate::{Error, Result, Shape, Tensor};

fn check_film_arg(x: &Tensor, param: &Tensor, n: usize, c: usize, op: &'static str) -> Result<()> {
    check_f16_or_same(x, param, op)?;
    let dims = param.dims();
    if dims != [n, c] && dims != [n, c, 1, 1] {
        return Err(Error::ShapeMismatch { op, lhs: Shape::new(&[n, c]), rhs: param.shape().clone() });
    }
    Ok(())
}

impl Tensor {
    /// Fused GroupNorm + optional activation (`None`, `Gelu`, `Silu`) over NCHW `[N, C, H, W]`.
    pub fn group_norm_act(
        &self,
        num_groups: usize,
        weight: Option<&Tensor>,
        bias: Option<&Tensor>,
        eps: f32,
        act: NormAct,
    ) -> Result<Tensor> {
        self.group_norm_film_act(num_groups, weight, bias, None, None, eps, act)
    }

    /// Fused GroupNorm + optional per-sample FiLM `(1 + film_scale) * y + film_shift` + optional
    /// activation (`None`, `Gelu`, `Silu`) over NCHW `[N, C, H, W]`.
    ///
    /// - `weight` and `bias`, when present, have shape `[C]`.
    /// - `film_scale` and `film_shift`, when present, have shape `[N, C]` or `[N, C, 1, 1]`.
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm_film_act(
        &self,
        num_groups: usize,
        weight: Option<&Tensor>,
        bias: Option<&Tensor>,
        film_scale: Option<&Tensor>,
        film_shift: Option<&Tensor>,
        eps: f32,
        act: NormAct,
    ) -> Result<Tensor> {
        if film_scale.is_none() && film_shift.is_none() && act == NormAct::None {
            return self.group_norm(num_groups, weight, bias, eps);
        }
        let op = "group_norm_film_act";
        let (n, c, _h, _w) = check_group_norm_base(self, num_groups, weight, bias, eps, op)?;
        for fp in [film_scale, film_shift].into_iter().flatten() {
            check_film_arg(self, fp, n, c, op)?;
        }

        #[cfg(target_arch = "x86_64")]
        if act == NormAct::Silu
            && let (Some(gamma), Some(beta), None, None) = (weight, bias, film_scale, film_shift)
            && let Some(y) = crate::cpu::conditioned::group_silu(self, num_groups, gamma, beta, eps)?
        {
            return Ok(y);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if act == NormAct::Gelu
            && let (Some(gamma), Some(beta)) = (weight, bias)
            && film_scale.is_some() == film_shift.is_some()
            && let Some(y) = crate::cpu::conditioned::group_gelu(
                self,
                num_groups,
                gamma,
                beta,
                film_scale.zip(film_shift),
                eps,
            )?
        {
            return Ok(y);
        }
        modulated_norm(
            self,
            [weight, bias, film_scale, film_shift],
            eps,
            Modulation::Film { batch: n, groups: num_groups, act },
            op,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn group_norm_film_act_backward_composite(
    x: &Tensor,
    g: &Tensor,
    num_groups: usize,
    w: Option<&Tensor>,
    b: Option<&Tensor>,
    fs: Option<&Tensor>,
    fb: Option<&Tensor>,
    stats: &Tensor,
    act: NormAct,
    need: [bool; 5],
) -> Result<SmallVec<[Option<Tensor>; 2]>> {
    let (n, c, h, wi) = x.dims4()?;
    if let Some(early) = empty_or_unused_norm_grads(x, &[w, b, fs, fb], &need, n == 0)? {
        return Ok(early);
    }
    let [need_x, need_w, need_b, need_fs, need_fb] = need;
    crate::with_no_grad(|| {
        let g32 = to_f32_detached(g)?;
        let (w32, b32, fs32, fb32) = (
            w.map(to_f32_detached).transpose()?,
            b.map(to_f32_detached).transpose()?,
            fs.map(to_f32_detached).transpose()?,
            fb.map(to_f32_detached).transpose()?,
        );
        let group_size = (c / num_groups) * h * wi;
        let xh_g = (need_x || need_w || need_fs || act != NormAct::None)
            .then(|| -> Result<Tensor> {
                let x32 = to_f32_detached(x)?;
                let (mean, rstd_s, scale) =
                    (stats.narrow(1, 0, 1)?, stats.narrow(1, 1, 1)?, stats.narrow(1, 2, 1)?);
                x32.reshape([n * num_groups, group_size])?.mul(&scale)?.sub(&mean.mul(&scale)?)?.mul(&rstd_s)
            })
            .transpose()?;
        let xh = xh_g.as_ref().map(|t| t.reshape([n, c, h, wi])).transpose()?;
        let u = (need_fs || act != NormAct::None)
            .then(|| -> Result<Tensor> {
                let mut u = xh.as_ref().unwrap().clone();
                if let Some(wt) = &w32 {
                    u = u.mul(&wt.reshape([1, c, 1, 1])?)?;
                }
                if let Some(bt) = &b32 {
                    u = u.add(&bt.reshape([1, c, 1, 1])?)?;
                }
                Ok(u)
            })
            .transpose()?;
        let s_eff = fs32.as_ref().map(|t| t.reshape([n, c, 1, 1])?.add_scalar(1.0)).transpose()?;
        let dz = match act {
            NormAct::None => g32,
            NormAct::Gelu | NormAct::Silu => {
                let mut z = u.as_ref().unwrap().clone();
                if let Some(s) = &s_eff {
                    z = z.mul(s)?;
                }
                if let Some(t) = &fb32 {
                    z = z.add(&t.reshape([n, c, 1, 1])?)?;
                }
                let uop = if act == NormAct::Gelu { UnaryOp::Gelu } else { UnaryOp::Silu };
                let bk = z.backend()?;
                Tensor::wrap(
                    with_views_of([&z, &g32], |[zv, gv]| bk.unary_backward(uop, zv, gv))?,
                    z.shape().clone(),
                    "group_norm_film_act",
                )?
            }
        };
        let dfs = need_fs
            .then(|| {
                let fst = fs.unwrap();
                cast_dtype(
                    dz.mul(u.as_ref().unwrap())?.sum([2, 3], false)?.reshape(fst.shape())?,
                    fst.dtype(),
                )
            })
            .transpose()?;
        let dfb = need_fb
            .then(|| {
                let fbt = fb.unwrap();
                cast_dtype(dz.sum([2, 3], false)?.reshape(fbt.shape())?, fbt.dtype())
            })
            .transpose()?;
        let du = (need_x || need_w || need_b)
            .then(|| match &s_eff {
                Some(s) => dz.mul(s),
                None => Ok(dz),
            })
            .transpose()?;
        let dx = need_x
            .then(|| {
                let dx32 = gn_dx_from_du(
                    du.as_ref().unwrap(),
                    xh_g.as_ref().unwrap(),
                    w32.as_ref(),
                    stats,
                    (n, c, h, wi, num_groups),
                )?;
                cast_dtype(dx32, x.dtype())
            })
            .transpose()?;
        super::modulated_grads(dx, du.as_ref(), xh.as_ref(), [w, b, fs, fb], need, [dfs, dfb], &[0, 2, 3])
    })
}
