//! Fused GroupNorm + optional FiLM `(1 + scale) * y + shift` + activation (`None` / `Gelu` / `Silu`).

use smallvec::SmallVec;

use super::{check_group_norm_base, gn_dx_from_du, opt_norm_unsupported, wrap_param_grad};
use crate::backend::{NormAct, UnaryOp};
use crate::ops::{with_views_dyn, with_views_of};
use crate::{DType, Error, Result, Shape, Tensor};

fn check_film_arg(x: &Tensor, param: &Tensor, n: usize, c: usize, op: &'static str) -> Result<()> {
    x.check_same_device(param, op)?;
    if !(x.dtype() == DType::F16 && param.dtype() == DType::F32) {
        param.check_float_like(x, op)?;
    }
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
        let fsi = film_scale.map(|t| {
            ts.push(t);
            ts.len() - 1
        });
        let fbi = film_shift.map(|t| {
            ts.push(t);
            ts.len() - 1
        });
        let fused = opt_norm_unsupported(
            self.dtype() == DType::F16,
            with_views_dyn(&ts, |v| {
                b.group_norm_film_act(
                    v[0],
                    num_groups,
                    wi.map(|i| v[i]),
                    bi.map(|i| v[i]),
                    fsi.map(|i| v[i]),
                    fbi.map(|i| v[i]),
                    eps,
                    act,
                )
            }),
        )?;
        let Some((ys, ss)) = fused else {
            return group_norm_film_act_composite(
                self, num_groups, weight, bias, film_scale, film_shift, eps, act,
            );
        };
        let out = Tensor::wrap(ys, self.shape().clone(), op)?;
        if !Tensor::needs_track(&ts) {
            return Ok(out);
        }
        let ng = n * num_groups;
        let stats = Tensor::wrap(ss, Shape::new(&[ng, 3]), op)?;
        let saved: SmallVec<[_; 1]> = smallvec::smallvec![stats.saved_cell()];
        let (x_inp, x) = (self.clone(), self.detach());
        let (w_inp, b_inp) = (weight.cloned(), bias.cloned());
        let (fs_inp, fb_inp) = (film_scale.cloned(), film_shift.cloned());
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
                fs_inp.as_ref().is_some_and(Tensor::requires_grad),
                fb_inp.as_ref().is_some_and(Tensor::requires_grad),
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
                let fsi = fs_inp.as_ref().map(|t| {
                    bts.push(t);
                    bts.len() - 1
                });
                let fbi = fb_inp.as_ref().map(|t| {
                    bts.push(t);
                    bts.len() - 1
                });
                opt_norm_unsupported(
                    x.dtype() == DType::F16,
                    with_views_dyn(&bts, |v| {
                        b.group_norm_film_act_backward(
                            v[0],
                            v[1],
                            num_groups,
                            wi.map(|i| v[i]),
                            bi.map(|i| v[i]),
                            fsi.map(|i| v[i]),
                            fbi.map(|i| v[i]),
                            v[2],
                            act,
                            need,
                        )
                    }),
                )?
            };
            let Some([dxs, dws, dbs, dfss, dfbs]) = res else {
                return group_norm_film_act_backward_composite(
                    &x,
                    g,
                    num_groups,
                    w_inp.as_ref(),
                    b_inp.as_ref(),
                    fs_inp.as_ref(),
                    fb_inp.as_ref(),
                    &stats,
                    act,
                    need,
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
            if let Some(fst) = &fs_inp {
                gs.push(wrap_param_grad(dfss, fst.shape().clone(), fst.dtype(), op)?);
            }
            if let Some(fbt) = &fb_inp {
                gs.push(wrap_param_grad(dfbs, fbt.shape().clone(), fbt.dtype(), op)?);
            }
            Ok(gs)
        }))
    }
}

#[allow(clippy::too_many_arguments)]
fn group_norm_film_act_composite(
    x: &Tensor,
    num_groups: usize,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    film_scale: Option<&Tensor>,
    film_shift: Option<&Tensor>,
    eps: f32,
    act: NormAct,
) -> Result<Tensor> {
    if x.dtype() == DType::F16 {
        let x32 = x.to_dtype(DType::F32)?;
        let w32 = weight.map(|t| t.to_dtype(DType::F32)).transpose()?;
        let b32 = bias.map(|t| t.to_dtype(DType::F32)).transpose()?;
        let fs32 = film_scale.map(|t| t.to_dtype(DType::F32)).transpose()?;
        let fb32 = film_shift.map(|t| t.to_dtype(DType::F32)).transpose()?;
        return group_norm_film_act_composite(
            &x32,
            num_groups,
            w32.as_ref(),
            b32.as_ref(),
            fs32.as_ref(),
            fb32.as_ref(),
            eps,
            act,
        )?
        .to_dtype(DType::F16);
    }
    let (n, c, _, _) = x.dims4()?;
    let mut y = x.group_norm(num_groups, weight, bias, eps)?;
    if let Some(fs) = film_scale {
        let s = if fs.rank() == 2 { fs.reshape([n, c, 1, 1])? } else { fs.clone() };
        y = y.mul(&s.add_scalar(1.0)?)?;
    }
    if let Some(fb) = film_shift {
        let t = if fb.rank() == 2 { fb.reshape([n, c, 1, 1])? } else { fb.clone() };
        y = y.add(&t)?;
    }
    match act {
        NormAct::None => Ok(y),
        NormAct::Gelu => y.gelu(),
        NormAct::Silu => y.silu(),
    }
}

fn to_f32_detached(t: &Tensor) -> Result<Tensor> {
    let d = t.detach();
    if d.dtype() == DType::F32 { Ok(d) } else { d.to_dtype(DType::F32) }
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
    let [need_x, need_w, need_b, need_fs, need_fb] = need;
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
        if let Some(fst) = fs {
            out.push(need_fs.then(|| fst.zeros_like()).transpose()?);
        }
        if let Some(fbt) = fb {
            out.push(need_fb.then(|| fbt.zeros_like()).transpose()?);
        }
        return Ok(out);
    }
    if !need.iter().any(|&v| v) {
        let mut out: SmallVec<[Option<Tensor>; 2]> = smallvec::smallvec![None];
        for present in [w.is_some(), b.is_some(), fs.is_some(), fb.is_some()] {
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
        let fs32 = fs.map(to_f32_detached).transpose()?;
        let fb32 = fb.map(to_f32_detached).transpose()?;
        let group_size = (c / num_groups) * h * wi;
        let need_xh = need_x || need_w || need_fs || act != NormAct::None;
        let xh_g = if need_xh {
            let x32 = to_f32_detached(x)?;
            let mean = stats.narrow(1, 0, 1)?;
            let rstd_s = stats.narrow(1, 1, 1)?;
            let scale = stats.narrow(1, 2, 1)?;
            Some(
                x32.reshape([n * num_groups, group_size])?
                    .mul(&scale)?
                    .sub(&mean.mul(&scale)?)?
                    .mul(&rstd_s)?,
            )
        } else {
            None
        };
        let xh = xh_g.as_ref().map(|t| t.reshape([n, c, h, wi])).transpose()?;
        let u = if need_fs || act != NormAct::None {
            let mut u = xh.as_ref().unwrap().clone();
            if let Some(wt) = &w32 {
                u = u.mul(&wt.reshape([1, c, 1, 1])?)?;
            }
            if let Some(bt) = &b32 {
                u = u.add(&bt.reshape([1, c, 1, 1])?)?;
            }
            Some(u)
        } else {
            None
        };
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
                let raw = with_views_of([&z, &g32], |[zv, gv]| bk.unary_backward(uop, zv, gv))?;
                Tensor::wrap(raw, z.shape().clone(), "group_norm_film_act")?
            }
        };
        let dfs = if need_fs {
            let fst = fs.unwrap();
            let raw = dz.mul(u.as_ref().unwrap())?.sum([2, 3], false)?.reshape(fst.shape())?;
            Some(if fst.dtype() == DType::F32 { raw } else { raw.to_dtype(fst.dtype())? })
        } else {
            None
        };
        let dfb = if need_fb {
            let fbt = fb.unwrap();
            let raw = dz.sum([2, 3], false)?.reshape(fbt.shape())?;
            Some(if fbt.dtype() == DType::F32 { raw } else { raw.to_dtype(fbt.dtype())? })
        } else {
            None
        };
        let du = if need_x || need_w || need_b {
            Some(match &s_eff {
                Some(s) => dz.mul(s)?,
                None => dz,
            })
        } else {
            None
        };
        let dx = if need_x {
            let dx32 = gn_dx_from_du(
                du.as_ref().unwrap(),
                xh_g.as_ref().unwrap(),
                w32.as_ref(),
                stats,
                (n, c, h, wi, num_groups),
            )?;
            Some(if x_dt == DType::F32 { dx32 } else { dx32.to_dtype(x_dt)? })
        } else {
            None
        };
        let sum_ch = |t: Tensor, dt: DType| -> Result<Tensor> {
            let s = t.sum([0, 2, 3], false)?;
            if dt == DType::F32 { Ok(s) } else { s.to_dtype(dt) }
        };
        let mut out: SmallVec<[Option<Tensor>; 2]> = smallvec::smallvec![dx];
        if let Some(wt) = w {
            out.push(
                need_w
                    .then(|| sum_ch(du.as_ref().unwrap().mul(xh.as_ref().unwrap())?, wt.dtype()))
                    .transpose()?,
            );
        }
        if let Some(bt) = b {
            out.push(need_b.then(|| sum_ch(du.as_ref().unwrap().clone(), bt.dtype())).transpose()?);
        }
        if fs.is_some() {
            out.push(dfs);
        }
        if fb.is_some() {
            out.push(dfb);
        }
        Ok(out)
    })
}
