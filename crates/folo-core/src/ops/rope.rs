//! Fused 2-D spatial rotary positional embedding (`Tensor::rope2d`) and fused QKV split + QK-RMSNorm +
//! 2-D RoPE (`Tensor::qkv_qk_norm_rope2d`).

use smallvec::SmallVec;

use super::{grads, with_views_dyn, with_views_of};
use crate::backend::{QkvNormRopeParams, Rope2dViews};
use crate::{CpuStorage, DType, Error, Result, Shape, Storage, Tensor};

fn opt_rope_unsupported<T>(has_f16: bool, r: Result<T>) -> Result<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(Error::NotSupported { .. }) => Ok(None),
        Err(Error::UnsupportedDType { .. } | Error::DTypeMismatch { .. }) if has_f16 => Ok(None),
        Err(e) => Err(e),
    }
}

pub(super) fn to_f32_detached(t: &Tensor) -> Result<Tensor> {
    let d = t.detach();
    if d.dtype() == DType::F32 { Ok(d) } else { d.to_dtype(DType::F32) }
}

fn rope2d_cpu_f32(
    x: &Tensor,
    cos_h: &Tensor,
    sin_h: &Tensor,
    cos_w: &Tensor,
    sin_w: &Tensor,
    inverse: bool,
) -> Result<Tensor> {
    let (b, heads, n, d) = x.dims4()?;
    let ((h, q), (w, _), total) = (cos_h.dims2()?, cos_w.dims2()?, x.numel());
    if total == 0 {
        return Tensor::zeros_with(x.shape(), DType::F32, x.device());
    }
    let (ch_t, sh_t, cw_t, sw_t) = crate::with_no_grad(|| {
        Ok::<_, Error>((
            to_f32_detached(cos_h)?,
            to_f32_detached(sin_h)?,
            to_f32_detached(cos_w)?,
            to_f32_detached(sin_w)?,
        ))
    })?;
    let sign = if inverse { -1.0f32 } else { 1.0f32 };
    let out =
        with_views_of([x, &ch_t, &sh_t, &cw_t, &sw_t], |[xv, chv, shv, cwv, swv]| -> Result<Vec<f32>> {
            let xs = crate::cpu::contiguous_f32(&xv, "rope2d")?;
            let ch = crate::cpu::contiguous_f32(&chv, "rope2d")?;
            let sh = crate::cpu::contiguous_f32(&shv, "rope2d")?;
            let cw = crate::cpu::contiguous_f32(&cwv, "rope2d")?;
            let sw = crate::cpu::contiguous_f32(&swv, "rope2d")?;
            let mut dst = crate::cpu::alloc_uninit(total);
            let plane = n * d;
            let run_plane = |p_idx: usize, out_plane: &mut [f32]| {
                let src_plane = &xs[p_idx * plane..(p_idx + 1) * plane];
                for yi in 0..h {
                    let (ch_row, sh_row) = (&ch[yi * q..(yi + 1) * q], &sh[yi * q..(yi + 1) * q]);
                    for xi in 0..w {
                        let (cw_row, sw_row) = (&cw[xi * q..(xi + 1) * q], &sw[xi * q..(xi + 1) * q]);
                        let off = (yi * w + xi) * d;
                        let (src, out) = (&src_plane[off..off + d], &mut out_plane[off..off + d]);
                        let (s0, s1, s2, s3) =
                            (&src[..q], &src[q..2 * q], &src[2 * q..3 * q], &src[3 * q..4 * q]);
                        let (y01, y23) = out.split_at_mut(2 * q);
                        let ((o0, o1), (o2, o3)) = (y01.split_at_mut(q), y23.split_at_mut(q));
                        for j in 0..q {
                            let (a, b_v, c, s) = (s0[j], s1[j], ch_row[j], sh_row[j] * sign);
                            (o0[j], o1[j]) = (a * c - b_v * s, a * s + b_v * c);
                            let (a, b_v, c, s) = (s2[j], s3[j], cw_row[j], sw_row[j] * sign);
                            (o2[j], o3[j]) = (a * c - b_v * s, a * s + b_v * c);
                        }
                    }
                }
            };
            let bh = b * heads;
            if total >= crate::cpu::PAR_MIN && bh > 1 {
                crate::cpu::par_chunks(&mut dst, plane, &run_plane);
            } else {
                for p_idx in 0..bh {
                    run_plane(p_idx, &mut dst[p_idx * plane..(p_idx + 1) * plane]);
                }
            }
            Ok(dst)
        })?;
    Tensor::from_storage(Storage::Cpu(CpuStorage::F32(out)), x.shape().clone())
}

fn rope2d_composite(
    x: &Tensor,
    cos_h: &Tensor,
    sin_h: &Tensor,
    cos_w: &Tensor,
    sin_w: &Tensor,
    inverse: bool,
) -> Result<Tensor> {
    let ((b, heads, n, d), (h, q), (w, _), dt) = (x.dims4()?, cos_h.dims2()?, cos_w.dims2()?, x.dtype());
    if x.numel() == 0 {
        return Tensor::zeros_with(x.shape(), dt, x.device());
    }
    crate::with_no_grad(|| {
        let x5 = to_f32_detached(x)?.reshape([b, heads, h, w, d])?;
        let ch = to_f32_detached(cos_h)?.reshape([1, 1, h, 1, q])?;
        let sh_r = to_f32_detached(sin_h)?.reshape([1, 1, h, 1, q])?;
        let sh = if inverse { sh_r.neg()? } else { sh_r };
        let (xy1, xy2) = (x5.narrow(4, 0, q)?, x5.narrow(4, q, q)?);
        let (ry1, ry2) = (xy1.mul(&ch)?.sub(&xy2.mul(&sh)?)?, xy1.mul(&sh)?.add(&xy2.mul(&ch)?)?);
        let cw = to_f32_detached(cos_w)?.reshape([1, 1, 1, w, q])?;
        let sw_r = to_f32_detached(sin_w)?.reshape([1, 1, 1, w, q])?;
        let sw = if inverse { sw_r.neg()? } else { sw_r };
        let (xx1, xx2) = (x5.narrow(4, 2 * q, q)?, x5.narrow(4, 3 * q, q)?);
        let (rx1, rx2) = (xx1.mul(&cw)?.sub(&xx2.mul(&sw)?)?, xx1.mul(&sw)?.add(&xx2.mul(&cw)?)?);
        let y = Tensor::cat(&[ry1, ry2, rx1, rx2], 4)?.reshape([b, heads, n, d])?;
        if dt == DType::F32 { Ok(y) } else { y.to_dtype(dt) }
    })
}

fn rope2d_raw(
    x: &Tensor,
    cos_h: &Tensor,
    sin_h: &Tensor,
    cos_w: &Tensor,
    sin_w: &Tensor,
    inverse: bool,
) -> Result<Tensor> {
    if x.numel() == 0 {
        return Tensor::zeros_with(x.shape(), x.dtype(), x.device());
    }
    if x.device().is_cpu() && x.dtype() == DType::F32 {
        return rope2d_cpu_f32(x, cos_h, sin_h, cos_w, sin_w, inverse);
    }
    let has_f16 = [x, cos_h, sin_h, cos_w, sin_w].iter().any(|t| t.dtype() == DType::F16);
    let be = x.backend()?;
    let fused = opt_rope_unsupported(
        has_f16,
        with_views_of([x, cos_h, sin_h, cos_w, sin_w], |[xv, chv, shv, cwv, swv]| {
            be.rope2d(xv, chv, shv, cwv, swv, inverse)
        }),
    )?;
    match fused {
        Some(s) => Tensor::wrap(s, x.shape().clone(), "rope2d"),
        None => rope2d_composite(x, cos_h, sin_h, cos_w, sin_w, inverse),
    }
}

fn rope2d_table_grads_one(
    x: &Tensor,
    g: &Tensor,
    (b, heads, gh, gw, d): (usize, usize, usize, usize, usize),
    req: [bool; 4],
) -> Result<[Option<Tensor>; 4]> {
    let q = d / 4;
    let (x5, g5) = (
        to_f32_detached(x)?.reshape([b, heads, gh, gw, d])?,
        to_f32_detached(g)?.reshape([b, heads, gh, gw, d])?,
    );
    let (x0, x1, g0, g1) =
        (x5.narrow(4, 0, q)?, x5.narrow(4, q, q)?, g5.narrow(4, 0, q)?, g5.narrow(4, q, q)?);
    let (x2, x3, g2, g3) =
        (x5.narrow(4, 2 * q, q)?, x5.narrow(4, 3 * q, q)?, g5.narrow(4, 2 * q, q)?, g5.narrow(4, 3 * q, q)?);
    Ok([
        req[0].then(|| g0.mul(&x0)?.add(&g1.mul(&x1)?)?.sum([0, 1, 3], false)).transpose()?,
        req[1].then(|| g1.mul(&x0)?.sub(&g0.mul(&x1)?)?.sum([0, 1, 3], false)).transpose()?,
        req[2].then(|| g2.mul(&x2)?.add(&g3.mul(&x3)?)?.sum([0, 1, 2], false)).transpose()?,
        req[3].then(|| g3.mul(&x2)?.sub(&g2.mul(&x3)?)?.sum([0, 1, 2], false)).transpose()?,
    ])
}

pub(super) type Rope2dArg<'a> = (&'a Tensor, &'a Tensor, &'a Tensor, &'a Tensor, usize, usize);

#[derive(Clone, Copy)]
pub(super) struct QkvCfg<'a> {
    pub b: usize,
    pub n: usize,
    pub h: usize,
    pub hd: usize,
    pub qk_norm: bool,
    pub w_q: Option<&'a Tensor>,
    pub w_k: Option<&'a Tensor>,
    pub eps_q: f32,
    pub eps_k: f32,
    pub rope2d: Option<Rope2dArg<'a>>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn validate_qkv_cfg<'a>(
    qkv: &Tensor,
    num_heads: usize,
    qk_norm: bool,
    w_q: Option<&'a Tensor>,
    w_k: Option<&'a Tensor>,
    eps_q: f32,
    eps_k: f32,
    rope2d: Option<Rope2dArg<'a>>,
    op: &'static str,
) -> Result<QkvCfg<'a>> {
    if !qkv.dtype().is_float() {
        return Err(Error::DTypeMismatch { op, expected: DType::F32, got: qkv.dtype() });
    }
    let (b, n, three_d) =
        qkv.dims3().map_err(|_| Error::invalid_shape(op, qkv.shape(), "expected [B, N, 3 * D]"))?;
    let denom = num_heads
        .checked_mul(3)
        .filter(|&v| v > 0)
        .ok_or_else(|| Error::invalid_arg(op, "num_heads must be positive without 3 * num_heads overflow"))?;
    if three_d == 0 || !three_d.is_multiple_of(denom) {
        return Err(Error::invalid_shape(
            op,
            qkv.shape(),
            format!("last dim {three_d} must be positive and divisible by 3 * num_heads ({denom})"),
        ));
    }
    let hd = three_d / denom;
    if !qk_norm && (w_q.is_some() || w_k.is_some()) {
        return Err(Error::invalid_arg(op, "w_q/w_k require qk_norm = true"));
    }
    if qk_norm && (!eps_q.is_finite() || eps_q < 0.0 || !eps_k.is_finite() || eps_k < 0.0) {
        return Err(Error::invalid_arg(op, format!("eps must be finite and >= 0 (got {eps_q}, {eps_k})")));
    }
    for w in [w_q, w_k].into_iter().flatten() {
        qkv.check_same_device(w, op)?;
        if !w.dtype().is_float() {
            return Err(Error::DTypeMismatch { op, expected: DType::F32, got: w.dtype() });
        }
        if w.dims() != [hd] {
            return Err(Error::ShapeMismatch { op, lhs: Shape::new(&[hd]), rhs: w.shape().clone() });
        }
    }
    if let Some((ch, sh, cw, sw, gh, gw)) = rope2d {
        if hd < 4 || !hd.is_multiple_of(4) {
            return Err(Error::invalid_shape(op, qkv.shape(), format!("head_dim {hd} not divisible by 4")));
        }
        if gh.checked_mul(gw) != Some(n) {
            return Err(Error::invalid_shape(op, qkv.shape(), format!("seq len {n} != {gh} * {gw}")));
        }
        let q = hd / 4;
        qkv.check_same_device_all(&[ch, sh, cw, sw], op)?;
        for (t, exp) in [(ch, [gh, q]), (sh, [gh, q]), (cw, [gw, q]), (sw, [gw, q])] {
            if !t.dtype().is_float() {
                return Err(Error::DTypeMismatch { op, expected: DType::F32, got: t.dtype() });
            }
            if t.dims() != exp {
                return Err(Error::ShapeMismatch { op, lhs: Shape::new(&exp), rhs: t.shape().clone() });
            }
        }
    }
    Ok(QkvCfg { b, n, h: num_heads, hd, qk_norm, w_q, w_k, eps_q, eps_k, rope2d })
}

fn rms_rstd_cpu(xs: &[f32], eps: f32) -> (f32, f32, f32) {
    let (mut sq, mut amax) = (0.0f32, 0.0f32);
    for &v in xs {
        sq += v * v;
        amax = amax.max(v.abs());
    }
    let (ms, eps_sqrt) = (sq / (xs.len() as f32), eps.sqrt());
    if !sq.is_nan() && (sq.is_infinite() || (ms < 1e-30 && eps < 1e-30)) && amax > 0.0 && amax.is_finite() {
        let s = amax.max(eps_sqrt) as f64;
        let usq: f64 = xs.iter().map(|&v| ((v as f64) / s).powi(2)).sum();
        let es = (eps_sqrt as f64) / s;
        let inv_rms_s = (1.0 / (usq / (xs.len() as f64) + es * es).sqrt()) as f32;
        return (((inv_rms_s as f64) / s) as f32, (1.0 / s) as f32, inv_rms_s);
    }
    (1.0 / (ms + eps).sqrt(), 0.0, 0.0)
}

fn qkv_cpu_f32(
    qkv: &Tensor,
    c: &QkvCfg<'_>,
    save_rstd: bool,
) -> Result<(Tensor, Tensor, Tensor, Option<Tensor>)> {
    let (b, n, h, hd, d, m) = (c.b, c.n, c.h, c.hd, c.h * c.hd, c.b * c.h * c.n);
    let vec_of = |t: Option<&Tensor>| -> Result<Option<Vec<f32>>> {
        t.map(|x| crate::with_no_grad(|| to_f32_detached(x)?.to_vec::<f32>())).transpose()
    };
    let (xs, wq, wk) = (qkv.to_vec::<f32>()?, vec_of(c.w_q)?, vec_of(c.w_k)?);
    let rtabs = match c.rope2d {
        Some((ch, sh, cw, sw, _, gw)) => Some((
            vec_of(Some(ch))?.unwrap(),
            vec_of(Some(sh))?.unwrap(),
            vec_of(Some(cw))?.unwrap(),
            vec_of(Some(sw))?.unwrap(),
            gw,
        )),
        None => None,
    };
    let total = m * hd;
    let (mut qo, mut ko, mut vo) =
        (crate::cpu::alloc_uninit(total), crate::cpu::alloc_uninit(total), crate::cpu::alloc_uninit(total));
    let mut rstd = if c.qk_norm && save_rstd { crate::cpu::alloc_uninit(2 * m) } else { Vec::new() };
    let q_dim = hd / 4;
    for bi in 0..b {
        for ni in 0..n {
            let row = (bi * n + ni) * (3 * d);
            let (yi, xi) = rtabs.as_ref().map_or((0, 0), |t| (ni / t.4, ni % t.4));
            for hi in 0..h {
                let dst = ((bi * h + hi) * n + ni) * hd;
                let qs = &xs[row + hi * hd..row + (hi + 1) * hd];
                let ks = &xs[row + d + hi * hd..row + d + (hi + 1) * hd];
                let (qd, kd) = (&mut qo[dst..dst + hd], &mut ko[dst..dst + hd]);
                vo[dst..dst + hd].copy_from_slice(&xs[row + 2 * d + hi * hd..row + 2 * d + (hi + 1) * hd]);
                if c.qk_norm {
                    let ((rq, siq, iq), (rk, sik, ik)) =
                        (rms_rstd_cpu(qs, c.eps_q), rms_rstd_cpu(ks, c.eps_k));
                    if save_rstd {
                        let idx = (bi * h + hi) * n + ni;
                        (rstd[idx], rstd[m + idx]) = (rq, rk);
                    }
                    for j in 0..hd {
                        let xhq = if siq == 0.0 { qs[j] * rq } else { (qs[j] * siq) * iq };
                        let xhk = if sik == 0.0 { ks[j] * rk } else { (ks[j] * sik) * ik };
                        qd[j] = wq.as_ref().map_or(xhq, |w| xhq * w[j]);
                        kd[j] = wk.as_ref().map_or(xhk, |w| xhk * w[j]);
                    }
                } else {
                    qd.copy_from_slice(qs);
                    kd.copy_from_slice(ks);
                }
                if let Some((ch, sh, cw, sw, _)) = &rtabs {
                    for s_out in [qd, kd] {
                        for j in 0..q_dim {
                            let (a, bv, cc, ss) =
                                (s_out[j], s_out[q_dim + j], ch[yi * q_dim + j], sh[yi * q_dim + j]);
                            (s_out[j], s_out[q_dim + j]) = (a * cc - bv * ss, a * ss + bv * cc);
                            let (a, bv, cc, ss) = (
                                s_out[2 * q_dim + j],
                                s_out[3 * q_dim + j],
                                cw[xi * q_dim + j],
                                sw[xi * q_dim + j],
                            );
                            (s_out[2 * q_dim + j], s_out[3 * q_dim + j]) =
                                (a * cc - bv * ss, a * ss + bv * cc);
                        }
                    }
                }
            }
        }
    }
    let sh = Shape::new(&[b, h, n, hd]);
    Ok((
        Tensor::from_storage(Storage::Cpu(CpuStorage::F32(qo)), sh.clone())?,
        Tensor::from_storage(Storage::Cpu(CpuStorage::F32(ko)), sh.clone())?,
        Tensor::from_storage(Storage::Cpu(CpuStorage::F32(vo)), sh)?,
        (c.qk_norm && save_rstd)
            .then(|| Tensor::from_storage(Storage::Cpu(CpuStorage::F32(rstd)), Shape::new(&[2, b, h, n])))
            .transpose()?,
    ))
}

fn qkv_composite(
    qkv: &Tensor,
    c: &QkvCfg<'_>,
    save_rstd: bool,
) -> Result<(Tensor, Tensor, Tensor, Option<Tensor>)> {
    let (b, n, h, hd, d, dt) = (c.b, c.n, c.h, c.hd, c.h * c.hd, qkv.dtype());
    crate::with_no_grad(|| {
        let qkv32 = to_f32_detached(qkv)?;
        let q0 = qkv32.narrow(2, 0, d)?.reshape([b, n, h, hd])?.transpose(1, 2)?.contiguous()?;
        let k0 = qkv32.narrow(2, d, d)?.reshape([b, n, h, hd])?.transpose(1, 2)?.contiguous()?;
        let v0 = qkv32.narrow(2, 2 * d, d)?.reshape([b, n, h, hd])?.transpose(1, 2)?.contiguous()?;
        let (mut q, mut k, rstd) = if c.qk_norm {
            let (wq, wk) = (c.w_q.map(to_f32_detached).transpose()?, c.w_k.map(to_f32_detached).transpose()?);
            let r = if save_rstd {
                let rq = q0.square()?.mean(-1, false)?.add_scalar(c.eps_q)?.rsqrt()?.reshape([1, b, h, n])?;
                let rk = k0.square()?.mean(-1, false)?.add_scalar(c.eps_k)?.rsqrt()?.reshape([1, b, h, n])?;
                Some(Tensor::cat(&[rq, rk], 0)?)
            } else {
                None
            };
            (q0.rms_norm(wq.as_ref(), c.eps_q)?, k0.rms_norm(wk.as_ref(), c.eps_k)?, r)
        } else {
            (q0, k0, None)
        };
        if let Some((ch, sh, cw, sw, _, _)) = c.rope2d {
            q = rope2d_raw(&q, ch, sh, cw, sw, false)?;
            k = rope2d_raw(&k, ch, sh, cw, sw, false)?;
        }
        let cast = |t: Tensor| if dt == DType::F32 { Ok(t) } else { t.to_dtype(dt) };
        Ok((cast(q)?, cast(k)?, cast(v0)?, rstd))
    })
}

fn qkv_bwd_composite(
    qkv: &Tensor,
    c: &QkvCfg<'_>,
    grads_in: [Option<&Tensor>; 3],
    rstd_qk: Option<&Tensor>,
    need: [bool; 3],
) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
    let (b, n, h, hd, d, dt) = (c.b, c.n, c.h, c.hd, c.h * c.hd, qkv.dtype());
    crate::with_no_grad(|| {
        let qkv32 = to_f32_detached(qkv)?;
        let part = |idx: usize,
                    g_opt: Option<&Tensor>,
                    w_opt: Option<&Tensor>,
                    nw: bool|
         -> Result<(Tensor, Option<Tensor>)> {
            let Some(gt) = g_opt else {
                return Ok((Tensor::zeros_with([b, n, d], DType::F32, qkv.device())?, None));
            };
            let g32 = to_f32_detached(gt)?;
            let gp = match c.rope2d {
                Some((ch, sh, cw, sw, _, _)) => rope2d_raw(&g32, ch, sh, cw, sw, true)?,
                None => g32,
            };
            if !c.qk_norm {
                return Ok((gp.transpose(1, 2)?.reshape([b, n, d])?, None));
            }
            let x0 = qkv32.narrow(2, idx * d, d)?.reshape([b, n, h, hd])?.transpose(1, 2)?;
            let r = rstd_qk.expect("rstd_qk").narrow(0, idx, 1)?.reshape([b, h, n, 1])?;
            let xh = x0.mul(&r)?;
            let w32 = w_opt.map(to_f32_detached).transpose()?;
            let gw = w32.as_ref().map_or_else(|| Ok(gp.clone()), |w| gp.mul(w))?;
            let c2 = gw.mul(&xh)?.mean(-1, true)?;
            let dx = r.mul(&gw.sub(&xh.mul(&c2)?)?)?.transpose(1, 2)?.reshape([b, n, d])?;
            let dw = match (nw, w_opt) {
                (true, Some(w)) => {
                    let s = gp.mul(&xh)?.sum([0, 1, 2], false)?;
                    Some(if w.dtype() == DType::F32 { s } else { s.to_dtype(w.dtype())? })
                }
                _ => None,
            };
            Ok((dx, dw))
        };
        let ((dx_q, dw_q), (dx_k, dw_k)) =
            (part(0, grads_in[0], c.w_q, need[1])?, part(1, grads_in[1], c.w_k, need[2])?);
        let dqkv = if need[0] {
            let dx_v = match grads_in[2] {
                Some(g) => to_f32_detached(g)?.transpose(1, 2)?.reshape([b, n, d])?,
                None => Tensor::zeros_with([b, n, d], DType::F32, qkv.device())?,
            };
            let cat = Tensor::cat(&[dx_q, dx_k, dx_v], 2)?;
            Some(if dt == DType::F32 { cat } else { cat.to_dtype(dt)? })
        } else {
            None
        };
        Ok((dqkv, dw_q, dw_k))
    })
}

fn with_qkv_params<'a, R>(
    qkv: &'a Tensor,
    extra: &[Option<&'a Tensor>],
    c: &QkvCfg<'a>,
    save_rstd: bool,
    f: impl FnOnce(&[crate::backend::View<'_>], &[Option<usize>], &QkvNormRopeParams<'_>) -> Result<R>,
) -> Result<Option<R>> {
    let mut ts: SmallVec<[&'a Tensor; 11]> = smallvec::smallvec![qkv];
    let mut push = |opt: Option<&'a Tensor>| {
        opt.map(|t| {
            ts.push(t);
            ts.len() - 1
        })
    };
    let ex_idx: SmallVec<[Option<usize>; 4]> = extra.iter().map(|&o| push(o)).collect();
    let (wqi, wki) = (push(c.w_q), push(c.w_k));
    let ri = c.rope2d.map(|(ch, sh, cw, sw, gh, gw)| {
        let base = ts.len();
        ts.extend([ch, sh, cw, sw]);
        (base, gh, gw)
    });
    let has_f16 = ts.iter().any(|t| t.dtype() == DType::F16);
    opt_rope_unsupported(
        has_f16,
        with_views_dyn(&ts, |vs| {
            let p = QkvNormRopeParams {
                num_heads: c.h,
                qk_norm: c.qk_norm,
                w_q: wqi.map(|i| vs[i]),
                w_k: wki.map(|i| vs[i]),
                eps_q: c.eps_q,
                eps_k: c.eps_k,
                rope2d: ri.map(|(i, grid_h, grid_w)| Rope2dViews {
                    cos_h: vs[i],
                    sin_h: vs[i + 1],
                    cos_w: vs[i + 2],
                    sin_w: vs[i + 3],
                    grid_h,
                    grid_w,
                }),
                save_rstd,
            };
            f(vs, &ex_idx, &p)
        }),
    )
}

pub(super) fn qkv_qk_norm_rope2d_raw(
    qkv: &Tensor,
    c: &QkvCfg<'_>,
    save_rstd: bool,
) -> Result<(Tensor, Tensor, Tensor, Option<Tensor>)> {
    const OP: &str = "qkv_qk_norm_rope2d";
    let out_shape = Shape::new(&[c.b, c.h, c.n, c.hd]);
    if qkv.numel() == 0 {
        let z = || Tensor::zeros_with(out_shape.clone(), qkv.dtype(), qkv.device());
        let r = (c.qk_norm && save_rstd)
            .then(|| Tensor::zeros_with([2, c.b, c.h, c.n], DType::F32, qkv.device()))
            .transpose()?;
        return Ok((z()?, z()?, z()?, r));
    }
    if qkv.device().is_cpu() && qkv.dtype() == DType::F32 {
        return qkv_cpu_f32(qkv, c, save_rstd);
    }
    if qkv.dtype() == DType::F16 && !crate::backend::computes_f16(qkv.device()) {
        return crate::with_no_grad(|| {
            let (q, k, v, r) = qkv_qk_norm_rope2d_raw(&qkv.detach().to_dtype(DType::F32)?, c, save_rstd)?;
            Ok((q.to_dtype(DType::F16)?, k.to_dtype(DType::F16)?, v.to_dtype(DType::F16)?, r))
        });
    }
    let be = qkv.backend()?;
    match with_qkv_params(qkv, &[], c, save_rstd, |vs, _, p| be.qkv_qk_norm_rope2d(vs[0], p))? {
        Some((qs, ks, vs, rs)) => Ok((
            Tensor::wrap(qs, out_shape.clone(), OP)?,
            Tensor::wrap(ks, out_shape.clone(), OP)?,
            Tensor::wrap(vs, out_shape, OP)?,
            rs.map(|s| Tensor::wrap(s, Shape::new(&[2, c.b, c.h, c.n]), OP)).transpose()?,
        )),
        None => qkv_composite(qkv, c, save_rstd),
    }
}

pub(super) fn qkv_qk_norm_rope2d_bwd_raw(
    qkv: &Tensor,
    c: &QkvCfg<'_>,
    grads_in: [Option<&Tensor>; 3],
    rstd_qk: Option<&Tensor>,
    need: [bool; 3],
) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
    const OP: &str = "qkv_qk_norm_rope2d_backward";
    if !need.iter().any(|&v| v) {
        return Ok((None, None, None));
    }
    if qkv.numel() == 0 {
        return Ok((
            need[0].then(|| qkv.zeros_like()).transpose()?,
            (need[1] && c.w_q.is_some()).then(|| c.w_q.unwrap().zeros_like()).transpose()?,
            (need[2] && c.w_k.is_some()).then(|| c.w_k.unwrap().zeros_like()).transpose()?,
        ));
    }
    if qkv.device().is_cpu() {
        return qkv_bwd_composite(qkv, c, grads_in, rstd_qk, need);
    }
    if qkv.dtype() == DType::F16 && !crate::backend::computes_f16(qkv.device()) {
        return crate::with_no_grad(|| {
            let (dqkv, dwq, dwk) =
                qkv_qk_norm_rope2d_bwd_raw(&qkv.detach().to_dtype(DType::F32)?, c, grads_in, rstd_qk, need)?;
            Ok((dqkv.map(|t| t.to_dtype(DType::F16)).transpose()?, dwq, dwk))
        });
    }
    let dt = qkv.dtype();
    let align = |g: Option<&Tensor>| -> Result<Option<Tensor>> {
        g.map(|t| if t.dtype() == dt { Ok(t.detach()) } else { crate::with_no_grad(|| t.to_dtype(dt)) })
            .transpose()
    };
    let (dq_a, dk_a, dv_a) = (align(grads_in[0])?, align(grads_in[1])?, align(grads_in[2])?);
    let be = qkv.backend()?;
    let fused = with_qkv_params(
        qkv,
        &[dq_a.as_ref(), dk_a.as_ref(), dv_a.as_ref(), rstd_qk],
        c,
        false,
        |vs, ex, p| {
            be.qkv_qk_norm_rope2d_backward(
                vs[0],
                ex[0].map(|i| vs[i]),
                ex[1].map(|i| vs[i]),
                ex[2].map(|i| vs[i]),
                ex[3].map(|i| vs[i]),
                p,
                need,
            )
        },
    )?;
    match fused {
        Some((dqkv_s, dwq_s, dwk_s)) => {
            let cast_w = |s: Option<Storage>, w: Option<&Tensor>| -> Result<Option<Tensor>> {
                match (s, w) {
                    (Some(st), Some(wt)) => {
                        let t = Tensor::wrap(st, Shape::new(&[c.hd]), OP)?;
                        if t.dtype() == wt.dtype() { Ok(Some(t)) } else { Ok(Some(t.to_dtype(wt.dtype())?)) }
                    }
                    _ => Ok(None),
                }
            };
            Ok((
                dqkv_s.map(|s| Tensor::wrap(s, qkv.shape().clone(), OP)).transpose()?,
                cast_w(dwq_s, c.w_q)?,
                cast_w(dwk_s, c.w_k)?,
            ))
        }
        None => qkv_bwd_composite(qkv, c, grads_in, rstd_qk, need),
    }
}

pub(super) fn qkv_rope2d_table_grads(
    qkv: &Tensor,
    c: &QkvCfg<'_>,
    dq: Option<&Tensor>,
    dk: Option<&Tensor>,
    rstd_qk: Option<&Tensor>,
    req: [bool; 4],
    dts: [DType; 4],
) -> Result<[Option<Tensor>; 4]> {
    let (b, n, h, hd, d) = (c.b, c.n, c.h, c.hd, c.h * c.hd);
    let (_, _, _, _, gh, gw) = c.rope2d.expect("rope2d");
    crate::with_no_grad(|| {
        let qkv32 = to_f32_detached(qkv)?;
        let mut acc: [Option<Tensor>; 4] = [None, None, None, None];
        for (idx, g_opt, w_opt) in [(0usize, dq, c.w_q), (1, dk, c.w_k)] {
            let Some(gt) = g_opt else { continue };
            let mut x = qkv32.narrow(2, idx * d, d)?.reshape([b, n, h, hd])?.transpose(1, 2)?;
            if c.qk_norm {
                x = x.mul(&rstd_qk.expect("rstd_qk").narrow(0, idx, 1)?.reshape([b, h, n, 1])?)?;
                if let Some(w) = w_opt {
                    x = x.mul(&to_f32_detached(w)?)?;
                }
            }
            let part = rope2d_table_grads_one(&x, gt, (b, h, gh, gw, hd), req)?;
            for (slot, p) in acc.iter_mut().zip(part) {
                if let Some(t) = p {
                    *slot = Some(match slot.take() {
                        Some(prev) => prev.add(&t)?,
                        None => t,
                    });
                }
            }
        }
        for i in 0..4 {
            if let Some(t) = acc[i].take() {
                acc[i] = Some(if dts[i] == DType::F32 { t } else { t.to_dtype(dts[i])? });
            }
        }
        Ok(acc)
    })
}

impl Tensor {
    /// Apply 2-D spatial rotary positional embeddings to `self` (`[B, H, h * w, D]`, `D >= 4` divisible
    /// by 4) using Y-axis tables `cos_h`, `sin_h` (`[h, D / 4]`) and X-axis tables `cos_w`, `sin_w`
    /// (`[w, D / 4]`).
    ///
    /// Tables may be `F32` or `F16` independently of `self`'s float dtype; all trig arithmetic runs in
    /// `F32` internally and outputs `self.dtype()`.
    pub fn rope2d(&self, cos_h: &Tensor, sin_h: &Tensor, cos_w: &Tensor, sin_w: &Tensor) -> Result<Tensor> {
        const OP: &str = "rope2d";
        self.check_same_device_all(&[cos_h, sin_h, cos_w, sin_w], OP)?;
        self.check_float(OP)?;
        for t in [cos_h, sin_h, cos_w, sin_w] {
            if !t.dtype().is_float() {
                return Err(Error::DTypeMismatch { op: OP, expected: DType::F32, got: t.dtype() });
            }
        }
        let (b, heads, n, d) =
            self.dims4().map_err(|_| Error::invalid_shape(OP, self.shape(), "expected [B, H, h * w, D]"))?;
        if d < 4 || !d.is_multiple_of(4) {
            return Err(Error::invalid_shape(
                OP,
                self.shape(),
                format!("head_dim must be >= 4 and divisible by 4 (got {d})"),
            ));
        }
        let q = d / 4;
        let (h, qh) =
            cos_h.dims2().map_err(|_| Error::invalid_shape(OP, cos_h.shape(), "cos_h must be [h, D/4]"))?;
        let (w, qw) =
            cos_w.dims2().map_err(|_| Error::invalid_shape(OP, cos_w.shape(), "cos_w must be [w, D/4]"))?;
        for (tab, exp) in [(cos_h, [h, q]), (sin_h, [h, q]), (cos_w, [w, q]), (sin_w, [w, q])] {
            if tab.dims() != exp || qh != q || qw != q {
                return Err(Error::ShapeMismatch { op: OP, lhs: Shape::new(&exp), rhs: tab.shape().clone() });
            }
        }
        if h.checked_mul(w) != Some(n) {
            return Err(Error::invalid_shape(
                OP,
                self.shape(),
                format!("sequence length {n} != h * w ({h} * {w})"),
            ));
        }

        let out = rope2d_raw(self, cos_h, sin_h, cos_w, sin_w, false)?;
        Ok(out.maybe_track(OP, &[self, cos_h, sin_h, cos_w, sin_w], || {
            let req = [
                self.requires_grad(),
                cos_h.requires_grad(),
                sin_h.requires_grad(),
                cos_w.requires_grad(),
                sin_w.requires_grad(),
            ];
            let any_tab = req[1..].iter().any(|&r| r);
            let saved_x = any_tab.then(|| self.detach());
            let (ch_d, sh_d, cw_d, sw_d) = (cos_h.detach(), sin_h.detach(), cos_w.detach(), sin_w.detach());
            let dts = [self.dtype(), cos_h.dtype(), sin_h.dtype(), cos_w.dtype(), sin_w.dtype()];
            move |g| {
                g.check_same_device(&ch_d, OP)?;
                g.check_float(OP)?;
                let dx = req[0]
                    .then(|| {
                        let r = rope2d_raw(g, &ch_d, &sh_d, &cw_d, &sw_d, true)?;
                        if r.dtype() == dts[0] { Ok(r) } else { r.to_dtype(dts[0]) }
                    })
                    .transpose()?;
                if !any_tab {
                    return Ok(grads![dx, None, None, None, None]);
                }
                let tg = crate::with_no_grad(|| {
                    let mut raw = rope2d_table_grads_one(
                        saved_x.as_ref().unwrap(),
                        g,
                        (b, heads, h, w, d),
                        [req[1], req[2], req[3], req[4]],
                    )?;
                    for i in 0..4 {
                        if let Some(t) = raw[i].take() {
                            raw[i] = Some(if dts[i + 1] == DType::F32 { t } else { t.to_dtype(dts[i + 1])? });
                        }
                    }
                    Ok::<_, Error>(raw)
                })?;
                Ok(grads![dx, tg[0].clone(), tg[1].clone(), tg[2].clone(), tg[3].clone()])
            }
        }))
    }

    /// Fused QKV split + optional per-head QK-RMSNorm + optional 2-D spatial RoPE over `[B, N, 3 * D]`,
    /// returning contiguous `(Q, K, V)` each of shape `[B, num_heads, N, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_qk_norm_rope2d(
        &self,
        num_heads: usize,
        qk_norm: bool,
        w_q: Option<&Tensor>,
        w_k: Option<&Tensor>,
        eps_q: f32,
        eps_k: f32,
        rope2d: Option<(&Tensor, &Tensor, &Tensor, &Tensor, usize, usize)>,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        const OP: &str = "qkv_qk_norm_rope2d";
        let cfg = validate_qkv_cfg(self, num_heads, qk_norm, w_q, w_k, eps_q, eps_k, rope2d, OP)?;
        let mut all_in: SmallVec<[&Tensor; 7]> = smallvec::smallvec![self];
        all_in.extend([w_q, w_k].into_iter().flatten());
        if let Some((ch, sh, cw, sw, _, _)) = rope2d {
            all_in.extend([ch, sh, cw, sw]);
        }
        let track = Tensor::needs_track(&all_in);
        let (q, k, v, rstd_qk) = qkv_qk_norm_rope2d_raw(self, &cfg, qk_norm && track)?;
        if !track {
            return Ok((q, k, v));
        }
        let rstd_cell = rstd_qk.as_ref().map(Tensor::saved_cell);
        let rope_det =
            rope2d.map(|(a, b, c, d, gh, gw)| (a.detach(), b.detach(), c.detach(), d.detach(), gh, gw));
        let rope_req = rope2d.map_or([false; 4], |(a, b, c, d, _, _)| {
            [a.requires_grad(), b.requires_grad(), c.requires_grad(), d.requires_grad()]
        });
        let rope_dts =
            rope2d.map_or([DType::F32; 4], |(a, b, c, d, _, _)| [a.dtype(), b.dtype(), c.dtype(), d.dtype()]);
        let (b, n, h, hd) = (cfg.b, cfg.n, cfg.h, cfg.hd);

        let attach_qk = |out: Tensor, is_q: bool, w_opt: Option<&Tensor>| -> Tensor {
            let mut ins: SmallVec<[&Tensor; 6]> = smallvec::smallvec![self];
            ins.extend(w_opt);
            if let Some((ch, sh, cw, sw, _, _)) = rope2d {
                ins.extend([ch, sh, cw, sw]);
            }
            if !Tensor::needs_track(&ins) {
                return out;
            }
            let saved: SmallVec<[_; 1]> = rstd_cell.iter().cloned().collect();
            let (qkv_d, qkv_req) = (self.detach(), self.requires_grad());
            let (w_d, w_req) = (w_opt.map(Tensor::detach), w_opt.is_some_and(Tensor::requires_grad));
            let (rstd_c, r_det) = (rstd_qk.clone(), rope_det.clone());
            out.track_saved_cells(OP, &ins, saved, move |g| {
                let r_ref = r_det.as_ref().map(|(a, b, c, d, gh, gw)| (a, b, c, d, *gh, *gw));
                let (wq_r, wk_r) =
                    (is_q.then_some(w_d.as_ref()).flatten(), (!is_q).then_some(w_d.as_ref()).flatten());
                let c_bw = QkvCfg { b, n, h, hd, qk_norm, w_q: wq_r, w_k: wk_r, eps_q, eps_k, rope2d: r_ref };
                let gin = if is_q { [Some(g), None, None] } else { [None, Some(g), None] };
                let (dqkv, dwq, dwk) = qkv_qk_norm_rope2d_bwd_raw(
                    &qkv_d,
                    &c_bw,
                    gin,
                    rstd_c.as_ref(),
                    [qkv_req, is_q && w_req, !is_q && w_req],
                )?;
                let mut gs: SmallVec<[Option<Tensor>; 2]> = smallvec::smallvec![dqkv];
                if w_d.is_some() {
                    gs.push(if is_q { dwq } else { dwk });
                }
                if r_det.is_some() {
                    if rope_req.iter().any(|&r| r) {
                        gs.extend(qkv_rope2d_table_grads(
                            &qkv_d,
                            &c_bw,
                            gin[0],
                            gin[1],
                            rstd_c.as_ref(),
                            rope_req,
                            rope_dts,
                        )?);
                    } else {
                        gs.extend([None, None, None, None]);
                    }
                }
                Ok(gs)
            })
        };

        let (q, k) = (attach_qk(q, true, w_q), attach_qk(k, false, w_k));
        let v = if self.requires_grad() {
            let qkv_d = self.detach();
            v.maybe_track(OP, &[self], || {
                move |g| {
                    let c_v = QkvCfg {
                        b,
                        n,
                        h,
                        hd,
                        qk_norm: false,
                        w_q: None,
                        w_k: None,
                        eps_q,
                        eps_k,
                        rope2d: None,
                    };
                    let (dqkv, _, _) = qkv_qk_norm_rope2d_bwd_raw(
                        &qkv_d,
                        &c_v,
                        [None, None, Some(g)],
                        None,
                        [true, false, false],
                    )?;
                    Ok(grads![dqkv])
                }
            })
        } else {
            v
        };
        Ok((q, k, v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use crate::testing::grad_check;

    fn make_tables(h: usize, w: usize, q: usize, rng: &mut Rng) -> (Tensor, Tensor, Tensor, Tensor) {
        let (th, tw) = (Tensor::randn([h, q], 0.0, 1.0, rng), Tensor::randn([w, q], 0.0, 1.0, rng));
        (th.cos().unwrap(), th.sin().unwrap(), tw.cos().unwrap(), tw.sin().unwrap())
    }

    #[test]
    fn rope2d_matches_composite_and_passes_grad_check() -> Result<()> {
        let mut rng = Rng::seed(401);
        for &(b, heads, h, w, d) in &[(2usize, 3usize, 2usize, 3usize, 4usize), (2, 2, 3, 2, 16)] {
            let x = Tensor::randn([b, heads, h * w, d], 0.0, 1.0, &mut rng);
            let (ch, sh, cw, sw) = make_tables(h, w, d / 4, &mut rng);
            let (got, want) =
                (x.rope2d(&ch, &sh, &cw, &sw)?, rope2d_composite(&x, &ch, &sh, &cw, &sw, false)?);
            assert!(
                got.to_vec::<f32>()?.iter().zip(want.to_vec::<f32>()?).all(|(a, b)| (a - b).abs() < 1e-6)
            );
            grad_check(|xs| xs[0].rope2d(&ch, &sh, &cw, &sw), std::slice::from_ref(&x))?;
            grad_check(
                |xs| xs[0].rope2d(&xs[1], &xs[2], &xs[3], &xs[4]),
                &[x.clone(), ch.clone(), sh.clone(), cw.clone(), sw.clone()],
            )?;
            let (ch16, sh16, cw16, sw16) = (
                ch.to_dtype(DType::F16)?,
                sh.to_dtype(DType::F16)?,
                cw.to_dtype(DType::F16)?,
                sw.to_dtype(DType::F16)?,
            );
            let got16 = x.rope2d(&ch16, &sh16, &cw16, &sw16)?;
            let want16 = rope2d_composite(&x, &ch16, &sh16, &cw16, &sw16, false)?;
            assert!(
                got16.to_vec::<f32>()?.iter().zip(want16.to_vec::<f32>()?).all(|(a, b)| (a - b).abs() < 1e-6)
            );
            grad_check(|xs| xs[0].rope2d(&ch16, &sh16, &cw16, &sw16), &[x])?;
        }
        let x_nc = Tensor::randn([2, 6, 3, 8], 0.0, 1.0, &mut rng).transpose(1, 2)?;
        let (ch_b, sh_b, cw_b, sw_b) = make_tables(5, 6, 2, &mut rng);
        let (ch, sh, cw, sw) =
            (ch_b.narrow(0, 1, 2)?, sh_b.narrow(0, 1, 2)?, cw_b.narrow(0, 2, 3)?, sw_b.narrow(0, 2, 3)?);
        let (got, want) =
            (x_nc.rope2d(&ch, &sh, &cw, &sw)?, rope2d_composite(&x_nc, &ch, &sh, &cw, &sw, false)?);
        assert!(got.to_vec::<f32>()?.iter().zip(want.to_vec::<f32>()?).all(|(a, b)| (a - b).abs() < 1e-6));
        grad_check(|xs| xs[0].transpose(1, 2)?.rope2d(&ch, &sh, &cw, &sw), &[x_nc.transpose(1, 2)?])?;
        let empty = Tensor::zeros([0, 2, 6, 8]).requires_grad_();
        let ey = empty.rope2d(&ch, &sh, &cw, &sw)?;
        assert_eq!(ey.dims(), &[0, 2, 6, 8]);
        assert_eq!(
            ey.backward_with(&Tensor::zeros([0, 2, 6, 8]))?.get(&empty).unwrap().dims(),
            &[0, 2, 6, 8]
        );
        assert!(Tensor::zeros([2, 6, 8]).rope2d(&ch, &sh, &cw, &sw).is_err());
        assert!(Tensor::zeros([1, 1, 6, 6]).rope2d(&ch, &sh, &cw, &sw).is_err());
        assert!(Tensor::zeros([1, 1, 5, 8]).rope2d(&ch, &sh, &cw, &sw).is_err());
        assert!(Tensor::zeros([1, 1, 6, 8]).rope2d(&Tensor::zeros([2, 3]), &sh, &cw, &sw).is_err());
        Ok(())
    }

    #[test]
    fn qkv_qk_norm_rope2d_matches_composite_and_passes_grad_check() -> Result<()> {
        let mut rng = Rng::seed(402);
        let (b, h, gh, gw, hd) = (2usize, 2usize, 2usize, 3usize, 8usize);
        let (n, d) = (gh * gw, h * hd);
        let qkv = Tensor::randn([b, n, 3 * d], 0.0, 1.0, &mut rng);
        let (wq, wk) = (Tensor::randn([hd], 1.0, 0.2, &mut rng), Tensor::randn([hd], 1.0, 0.2, &mut rng));
        let (ch, sh, cw, sw) = make_tables(gh, gw, hd / 4, &mut rng);
        let (a_q, a_k, a_v) = (
            Tensor::randn([b, h, n, hd], 0.0, 0.5, &mut rng),
            Tensor::randn([b, h, n, hd], 0.0, 0.5, &mut rng),
            Tensor::randn([b, h, n, hd], 0.0, 0.5, &mut rng),
        );
        for qk_norm in [false, true] {
            for use_rope in [false, true] {
                let r_arg = use_rope.then_some((&ch, &sh, &cw, &sw, gh, gw));
                let (wqr, wkr) = if qk_norm { (Some(&wq), Some(&wk)) } else { (None, None) };
                let (q, k, v) = qkv.qkv_qk_norm_rope2d(h, qk_norm, wqr, wkr, 1e-6, 1e-6, r_arg)?;
                let cfg = validate_qkv_cfg(&qkv, h, qk_norm, wqr, wkr, 1e-6, 1e-6, r_arg, "test")?;
                let (qr, kr, vr, _) = qkv_composite(&qkv, &cfg, false)?;
                for (g, w) in [(&q, &qr), (&k, &kr), (&v, &vr)] {
                    assert!(
                        g.to_vec::<f32>()?.iter().zip(w.to_vec::<f32>()?).all(|(a, b)| (a - b).abs() < 1e-5)
                    );
                }
                if qk_norm {
                    grad_check(
                        |xs| {
                            let (q, k, v) = xs[0].qkv_qk_norm_rope2d(
                                h,
                                true,
                                Some(&xs[1]),
                                Some(&xs[2]),
                                1e-6,
                                1e-6,
                                r_arg,
                            )?;
                            q.mul(&a_q)?.add(&k.mul(&a_k)?)?.add(&v.mul(&a_v)?)
                        },
                        &[qkv.clone(), wq.clone(), wk.clone()],
                    )?;
                } else {
                    grad_check(
                        |xs| {
                            let (q, k, v) =
                                xs[0].qkv_qk_norm_rope2d(h, false, None, None, 1e-6, 1e-6, r_arg)?;
                            q.mul(&a_q)?.add(&k.mul(&a_k)?)?.add(&v.mul(&a_v)?)
                        },
                        std::slice::from_ref(&qkv),
                    )?;
                }
            }
        }
        grad_check(
            |xs| {
                Ok(xs[0]
                    .qkv_qk_norm_rope2d(
                        h,
                        true,
                        Some(&wq),
                        Some(&wk),
                        1e-6,
                        1e-6,
                        Some((&ch, &sh, &cw, &sw, gh, gw)),
                    )?
                    .0)
            },
            std::slice::from_ref(&qkv),
        )?;
        let empty = Tensor::zeros([0, n, 3 * d]).requires_grad_();
        let (eq, ek, ev) = empty.qkv_qk_norm_rope2d(h, true, Some(&wq), Some(&wk), 1e-6, 1e-6, None)?;
        assert_eq!(
            (eq.dims(), ek.dims(), ev.dims()),
            (&[0, h, n, hd][..], &[0, h, n, hd][..], &[0, h, n, hd][..])
        );
        Ok(())
    }
}
