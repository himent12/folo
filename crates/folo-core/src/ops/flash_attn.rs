//! Fused online-softmax FlashAttention (`Tensor::flash_attn`, `Tensor::flash_attn_with`) and
//! end-to-end fused QKV + QK-RMSNorm + 2-D RoPE + FlashAttention (`Tensor::fused_qkv_flash_attn`).

use smallvec::SmallVec;

use super::rope::{
    QkvCfg, qkv_qk_norm_rope2d_bwd_raw, qkv_qk_norm_rope2d_raw, qkv_rope2d_table_grads, to_f32_detached,
    validate_qkv_cfg,
};
use super::{opt_unsupported, with_views_of};
use crate::backend::FlashAttnParams;
use crate::{CpuStorage, DType, Device, Error, Result, Shape, Storage, Tensor};

impl Tensor {
    /// Fused online-softmax FlashAttention over `[B, H, N_q, hd]` `q` and `[B, H, N_kv, hd]` `k`, `v`.
    pub fn flash_attn(q: &Tensor, k: &Tensor, v: &Tensor, scale: f32, causal: bool) -> Result<Tensor> {
        Self::flash_attn_with(q, k, v, scale, causal, 0, false)
    }

    /// [`Tensor::flash_attn`] with explicit KV-cache `past_len` and `out_bnhd` (`[B, N_q, H, hd]`) layout.
    pub fn flash_attn_with(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f32,
        causal: bool,
        past_len: usize,
        out_bnhd: bool,
    ) -> Result<Tensor> {
        const OP: &str = "flash_attn";
        let track = Tensor::needs_track(&[q, k, v]);
        let p = FlashAttnParams { scale, causal, past_len, out_bnhd, save_lse: track };
        validate_flash_attn([q, k, v], p, OP)?;
        let (out, lse) = flash_attn_raw([q, k, v], p)?;
        if !track {
            return Ok(out);
        }
        let lse_t = lse.expect("flash_attn lse");
        let saved: SmallVec<[_; 1]> = smallvec::smallvec![out.saved_cell(), lse_t.saved_cell()];
        let (qd, kd, vd, od) = (q.detach(), k.detach(), v.detach(), out.detach());
        let need = [q.requires_grad(), k.requires_grad(), v.requires_grad()];
        Ok(out.track_saved_cells(OP, &[q, k, v], saved, move |g| {
            let [dq, dk, dv] = flash_attn_bwd_raw([&qd, &kd, &vd, &od, g, &lse_t], p, need)?;
            Ok(smallvec::smallvec![dq, dk, dv])
        }))
    }

    /// Fused QKV split + optional QK-RMSNorm + optional 2-D RoPE + FlashAttention in 2 GPU dispatches.
    #[allow(clippy::too_many_arguments)]
    pub fn fused_qkv_flash_attn(
        &self,
        num_heads: usize,
        qk_norm: bool,
        w_q: Option<&Tensor>,
        w_k: Option<&Tensor>,
        eps_q: f32,
        eps_k: f32,
        rope2d: Option<(&Tensor, &Tensor, &Tensor, &Tensor, usize, usize)>,
        scale: f32,
        causal: bool,
        out_bnhd: bool,
    ) -> Result<Tensor> {
        const OP: &str = "fused_qkv_flash_attn";
        if !scale.is_finite() {
            return Err(Error::invalid_arg(OP, format!("scale must be finite (got {scale})")));
        }
        let cfg = validate_qkv_cfg(self, num_heads, qk_norm, w_q, w_k, eps_q, eps_k, rope2d, OP)?;
        let mut ins: SmallVec<[&Tensor; 7]> = smallvec::smallvec![self];
        ins.extend([w_q, w_k].into_iter().flatten());
        if let Some((ch, sh, cw, sw, _, _)) = rope2d {
            ins.extend([ch, sh, cw, sw]);
        }
        let track = Tensor::needs_track(&ins);
        let (q, k, v, rstd_qk) = qkv_qk_norm_rope2d_raw(self, &cfg, qk_norm && track)?;
        let fp = FlashAttnParams { scale, causal, past_len: 0, out_bnhd, save_lse: track };
        let (o4, lse) = flash_attn_raw([&q, &k, &v], fp)?;
        let out = if out_bnhd { o4.reshape([cfg.b, cfg.n, cfg.h * cfg.hd])? } else { o4.clone() };
        if !track {
            return Ok(out);
        }
        let (b, n, h, hd) = (cfg.b, cfg.n, cfg.h, cfg.hd);
        let lse_t = lse.expect("flash_attn lse");
        let mut saved: SmallVec<[_; 1]> = smallvec::smallvec![
            q.saved_cell(),
            k.saved_cell(),
            v.saved_cell(),
            o4.saved_cell(),
            lse_t.saved_cell()
        ];
        saved.extend(rstd_qk.as_ref().map(Tensor::saved_cell));
        let ((qkv_d, qkv_req), (wq_d, wq_req), (wk_d, wk_req)) = (
            (self.detach(), self.requires_grad()),
            (w_q.map(Tensor::detach), w_q.is_some_and(Tensor::requires_grad)),
            (w_k.map(Tensor::detach), w_k.is_some_and(Tensor::requires_grad)),
        );
        let rope_det =
            rope2d.map(|(a, b, c, d, gh, gw)| (a.detach(), b.detach(), c.detach(), d.detach(), gh, gw));
        let rope_req = rope2d.map_or([false; 4], |(a, b, c, d, _, _)| {
            [a.requires_grad(), b.requires_grad(), c.requires_grad(), d.requires_grad()]
        });
        let rope_dts =
            rope2d.map_or([DType::F32; 4], |(a, b, c, d, _, _)| [a.dtype(), b.dtype(), c.dtype(), d.dtype()]);
        Ok(out.track_saved_cells(OP, &ins, saved, move |g| {
            let g4 = if out_bnhd { g.reshape([b, n, h, hd])? } else { g.clone() };
            let any_rope = rope_req.iter().any(|&r| r);
            let need_qkv = [qkv_req || wq_req || any_rope, qkv_req || wk_req || any_rope, qkv_req];
            let [dq, dk, dv] = flash_attn_bwd_raw([&q, &k, &v, &o4, &g4, &lse_t], fp, need_qkv)?;
            let r_ref = rope_det.as_ref().map(|(a, b, c, d, gh, gw)| (a, b, c, d, *gh, *gw));
            let c_bw = QkvCfg {
                b,
                n,
                h,
                hd,
                qk_norm,
                w_q: wq_d.as_ref(),
                w_k: wk_d.as_ref(),
                eps_q,
                eps_k,
                rope2d: r_ref,
            };
            let (dqkv, dwq, dwk) = qkv_qk_norm_rope2d_bwd_raw(
                &qkv_d,
                &c_bw,
                [dq.as_ref(), dk.as_ref(), dv.as_ref()],
                rstd_qk.as_ref(),
                [qkv_req, wq_req, wk_req],
            )?;
            let mut gs: SmallVec<[Option<Tensor>; 2]> = smallvec::smallvec![dqkv];
            if wq_d.is_some() {
                gs.push(dwq);
            }
            if wk_d.is_some() {
                gs.push(dwk);
            }
            if rope_det.is_some() {
                if any_rope {
                    gs.extend(qkv_rope2d_table_grads(
                        &qkv_d,
                        &c_bw,
                        dq.as_ref(),
                        dk.as_ref(),
                        rstd_qk.as_ref(),
                        rope_req,
                        rope_dts,
                    )?);
                } else {
                    gs.extend([const { None }; 4]);
                }
            }
            Ok(gs)
        }))
    }
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn axpy_f32(dst: &mut [f32], src: &[f32], s: f32) {
    for (d, &x) in dst.iter_mut().zip(src) {
        *d += s * x;
    }
}

fn cast_dev_opt(t: Option<Tensor>, dev: Device, dt: DType) -> Result<Option<Tensor>> {
    t.map(|x| {
        let x = if x.device() == dev { x } else { x.to_device(dev)? };
        if x.dtype() == dt { Ok(x) } else { x.to_dtype(dt) }
    })
    .transpose()
}

fn cast_dev3(gs: [Option<Tensor>; 3], dev: Device, dt: DType) -> Result<[Option<Tensor>; 3]> {
    let [a, b, c] = gs;
    Ok([cast_dev_opt(a, dev, dt)?, cast_dev_opt(b, dev, dt)?, cast_dev_opt(c, dev, dt)?])
}

fn validate_flash_attn([q, k, v]: [&Tensor; 3], p: FlashAttnParams, op: &'static str) -> Result<()> {
    q.check_same_device_all(&[k, v], op)?;
    if !q.dtype().is_float() {
        return Err(Error::DTypeMismatch { op, expected: DType::F32, got: q.dtype() });
    }
    k.check_float_like(q, op)?;
    v.check_float_like(q, op)?;
    if !p.scale.is_finite() {
        return Err(Error::invalid_arg(op, format!("scale must be finite (got {})", p.scale)));
    }
    let (b, h, nq, hd) =
        q.dims4().map_err(|_| Error::invalid_shape(op, q.shape(), "expected [B, H, N_q, D]"))?;
    let (bk, hk, nkv, hdk) =
        k.dims4().map_err(|_| Error::invalid_shape(op, k.shape(), "expected [B, H, N_kv, D]"))?;
    if (bk, hk, hdk) != (b, h, hd) {
        return Err(Error::ShapeMismatch { op, lhs: Shape::new(&[b, h, nkv, hd]), rhs: k.shape().clone() });
    }
    if v.dims() != [b, h, nkv, hd] {
        return Err(Error::ShapeMismatch { op, lhs: k.shape().clone(), rhs: v.shape().clone() });
    }
    if p.causal && p.past_len < nkv && p.past_len.checked_add(nq).is_none() {
        return Err(Error::invalid_arg(op, "past_len + n_q overflow"));
    }
    Ok(())
}

fn flash_attn_cpu_f32([q, k, v]: [&Tensor; 3], p: FlashAttnParams) -> Result<(Tensor, Option<Tensor>)> {
    let ((b, h, nq, hd), (_, _, nkv, _)) = (q.dims4()?, k.dims4()?);
    let causal = p.causal && p.past_len < nkv;
    let (qv, kv, vv) = (q.to_vec::<f32>()?, k.to_vec::<f32>()?, v.to_vec::<f32>()?);
    let (mut out, mut sc) = (vec![0.0f32; b * h * nq * hd], vec![0.0f32; nkv]);
    let mut lse = if p.save_lse { vec![f32::NEG_INFINITY; b * h * nq] } else { Vec::new() };
    for bi in 0..b {
        for hi in 0..h {
            let (bh, kb) = (bi * h + hi, (bi * h + hi) * nkv * hd);
            for qi in 0..nq {
                let max_k = if causal { nkv.min(p.past_len + qi + 1) } else { nkv };
                if max_k == 0 {
                    continue;
                }
                let qr = &qv[(bh * nq + qi) * hd..(bh * nq + qi + 1) * hd];
                let mut m = f32::NEG_INFINITY;
                for (kj, s) in sc[..max_k].iter_mut().enumerate() {
                    *s = dot_f32(qr, &kv[kb + kj * hd..kb + (kj + 1) * hd]) * p.scale;
                    if s.is_nan() {
                        m = f32::NAN;
                    } else if !m.is_nan() && *s > m {
                        m = *s;
                    }
                }
                let mut l = 0.0f32;
                for s in &mut sc[..max_k] {
                    *s = (*s - m).exp();
                    l += *s;
                }
                if p.save_lse {
                    lse[bh * nq + qi] = if l == 0.0 { f32::NEG_INFINITY } else { m + l.ln() };
                }
                let inv_l = if l == 0.0 { 0.0 } else { 1.0 / l };
                let oo = if p.out_bnhd { ((bi * nq + qi) * h + hi) * hd } else { (bh * nq + qi) * hd };
                for (kj, &w) in sc[..max_k].iter().enumerate() {
                    axpy_f32(&mut out[oo..oo + hd], &vv[kb + kj * hd..kb + (kj + 1) * hd], w * inv_l);
                }
            }
        }
    }
    let o_sh = if p.out_bnhd { Shape::new(&[b, nq, h, hd]) } else { Shape::new(&[b, h, nq, hd]) };
    let l_t = p
        .save_lse
        .then(|| Tensor::from_storage(Storage::Cpu(CpuStorage::F32(lse)), Shape::new(&[b, h, nq])))
        .transpose()?;
    Ok((Tensor::from_storage(Storage::Cpu(CpuStorage::F32(out)), o_sh)?, l_t))
}

fn flash_attn_bwd_cpu_f32(
    [q, k, v, o, grad, lse]: [&Tensor; 6],
    p: FlashAttnParams,
    need: [bool; 3],
) -> Result<[Option<Tensor>; 3]> {
    let ((b, h, nq, hd), (_, _, nkv, _)) = (q.dims4()?, k.dims4()?);
    let causal = p.causal && p.past_len < nkv;
    let (qv, kv, vv) = (q.to_vec::<f32>()?, k.to_vec::<f32>()?, v.to_vec::<f32>()?);
    let (ov, gv, lv) = (o.to_vec::<f32>()?, grad.to_vec::<f32>()?, lse.to_vec::<f32>()?);
    let mut dq = if need[0] { vec![0.0f32; b * h * nq * hd] } else { Vec::new() };
    let mut dk = if need[1] { vec![0.0f32; b * h * nkv * hd] } else { Vec::new() };
    let mut dv = if need[2] { vec![0.0f32; b * h * nkv * hd] } else { Vec::new() };
    for bi in 0..b {
        for hi in 0..h {
            let (bh, kb) = (bi * h + hi, (bi * h + hi) * nkv * hd);
            for qi in 0..nq {
                let (l_i, max_k) =
                    (lv[bh * nq + qi], if causal { nkv.min(p.past_len + qi + 1) } else { nkv });
                if max_k == 0 || l_i <= -1e37 {
                    continue;
                }
                let qo = (bh * nq + qi) * hd;
                let oo = if p.out_bnhd { ((bi * nq + qi) * h + hi) * hd } else { qo };
                let (qr, gr) = (&qv[qo..qo + hd], &gv[oo..oo + hd]);
                let d_i = dot_f32(&ov[oo..oo + hd], gr);
                for kj in 0..max_k {
                    let ko = kb + kj * hd;
                    let (kr, vr) = (&kv[ko..ko + hd], &vv[ko..ko + hd]);
                    let prob = (dot_f32(qr, kr) * p.scale - l_i).exp();
                    let ds = prob * (dot_f32(gr, vr) - d_i) * p.scale;
                    if need[0] {
                        axpy_f32(&mut dq[qo..qo + hd], kr, ds);
                    }
                    if need[1] {
                        axpy_f32(&mut dk[ko..ko + hd], qr, ds);
                    }
                    if need[2] {
                        axpy_f32(&mut dv[ko..ko + hd], gr, prob);
                    }
                }
            }
        }
    }
    let wrap = |on: bool, data: Vec<f32>, sh: &Shape| {
        on.then(|| Tensor::from_storage(Storage::Cpu(CpuStorage::F32(data)), sh.clone())).transpose()
    };
    Ok([wrap(need[0], dq, q.shape())?, wrap(need[1], dk, k.shape())?, wrap(need[2], dv, v.shape())?])
}

fn flash_attn_raw([q, k, v]: [&Tensor; 3], p: FlashAttnParams) -> Result<(Tensor, Option<Tensor>)> {
    const OP: &str = "flash_attn";
    let ((b, h, nq, hd), (_, _, nkv, _)) = (q.dims4()?, k.dims4()?);
    let o_shape = if p.out_bnhd { Shape::new(&[b, nq, h, hd]) } else { Shape::new(&[b, h, nq, hd]) };
    let (dev, dt) = (q.device(), q.dtype());
    if b == 0 || nq == 0 || nkv == 0 {
        let l = p
            .save_lse
            .then(|| Tensor::full_with([b, h, nq], f32::NEG_INFINITY as f64, DType::F32, dev))
            .transpose()?;
        return Ok((Tensor::zeros_with(o_shape, dt, dev)?, l));
    }
    if dev.is_cpu() && dt == DType::F32 {
        return flash_attn_cpu_f32([q, k, v], p);
    }
    if dt == DType::F16 && !crate::backend::computes_f16(dev) {
        return crate::with_no_grad(|| {
            let (q32, k32, v32) = (to_f32_detached(q)?, to_f32_detached(k)?, to_f32_detached(v)?);
            let (o32, l) = flash_attn_raw([&q32, &k32, &v32], p)?;
            Ok((o32.to_dtype(DType::F16)?, l))
        });
    }
    let be = q.backend()?;
    if let Some((os, ls)) =
        opt_unsupported(with_views_of([q, k, v], |[qv, kv, vv]| be.flash_attn(qv, kv, vv, &p)))?
    {
        return Ok((
            Tensor::wrap(os, o_shape, OP)?,
            ls.map(|s| Tensor::wrap(s, Shape::new(&[b, h, nq]), OP)).transpose()?,
        ));
    }
    crate::with_no_grad(|| {
        let (qc, kc, vc) = (
            to_f32_detached(q)?.to_device(Device::Cpu)?,
            to_f32_detached(k)?.to_device(Device::Cpu)?,
            to_f32_detached(v)?.to_device(Device::Cpu)?,
        );
        let (o, l) = flash_attn_cpu_f32([&qc, &kc, &vc], p)?;
        Ok((cast_dev_opt(Some(o), dev, dt)?.unwrap(), cast_dev_opt(l, dev, DType::F32)?))
    })
}

fn flash_attn_bwd_raw(
    [q, k, v, o, grad, lse]: [&Tensor; 6],
    p: FlashAttnParams,
    need: [bool; 3],
) -> Result<[Option<Tensor>; 3]> {
    const OP: &str = "flash_attn_backward";
    if !need.iter().any(|&x| x) {
        return Ok([None, None, None]);
    }
    let ((b, _, nq, _), (_, _, nkv, _)) = (q.dims4()?, k.dims4()?);
    if b == 0 || nq == 0 || nkv == 0 {
        return Ok([
            need[0].then(|| q.zeros_like()).transpose()?,
            need[1].then(|| k.zeros_like()).transpose()?,
            need[2].then(|| v.zeros_like()).transpose()?,
        ]);
    }
    let (dev, dt) = (q.device(), q.dtype());
    if dev.is_cpu() && dt == DType::F32 {
        return flash_attn_bwd_cpu_f32([q, k, v, o, &to_f32_detached(grad)?, lse], p, need);
    }
    if dt == DType::F16 && !crate::backend::computes_f16(dev) {
        return crate::with_no_grad(|| {
            let (q32, k32, v32, o32, g32) = (
                to_f32_detached(q)?,
                to_f32_detached(k)?,
                to_f32_detached(v)?,
                to_f32_detached(o)?,
                to_f32_detached(grad)?,
            );
            cast_dev3(flash_attn_bwd_raw([&q32, &k32, &v32, &o32, &g32, lse], p, need)?, dev, dt)
        });
    }
    let g_al = if grad.dtype() == dt { grad.detach() } else { crate::with_no_grad(|| grad.to_dtype(dt))? };
    let be = q.backend()?;
    if let Some([dqs, dks, dvs]) =
        opt_unsupported(with_views_of([q, k, v, o, &g_al, lse], |[qv, kv, vv, ov, gv, lv]| {
            be.flash_attn_backward(qv, kv, vv, ov, gv, lv, &p, need)
        }))?
    {
        return Ok([
            dqs.map(|s| Tensor::wrap(s, q.shape().clone(), OP)).transpose()?,
            dks.map(|s| Tensor::wrap(s, k.shape().clone(), OP)).transpose()?,
            dvs.map(|s| Tensor::wrap(s, v.shape().clone(), OP)).transpose()?,
        ]);
    }
    crate::with_no_grad(|| {
        let to_cpu = |t: &Tensor| to_f32_detached(t)?.to_device(Device::Cpu);
        let f = [to_cpu(q)?, to_cpu(k)?, to_cpu(v)?, to_cpu(o)?, to_cpu(grad)?, lse.to_device(Device::Cpu)?];
        cast_dev3(flash_attn_bwd_cpu_f32([&f[0], &f[1], &f[2], &f[3], &f[4], &f[5]], p, need)?, dev, dt)
    })
}

#[cfg(test)]
mod flash_attn_tests {
    use super::*;
    use crate::rng::Rng;
    use crate::testing::grad_check;

    #[test]
    fn flash_attn_and_fused_qkv_cpu_parity_and_grad_check() -> Result<()> {
        let mut rng = Rng::seed(505);
        for (causal, past_len, out_bnhd, nq, nkv) in
            [(false, 0, false, 6, 6), (true, 0, false, 5, 5), (true, 3, true, 4, 7), (false, 0, true, 1, 5)]
        {
            let (b, h, hd, scale) = (2, 2, 8, (8.0f32).powf(-0.5));
            let [q, k, v] = [nq, nkv, nkv].map(|n| Tensor::randn([b, h, n, hd], 0.0, 0.8, &mut rng));
            let got = Tensor::flash_attn_with(&q, &k, &v, scale, causal, past_len, out_bnhd)?;
            let mut s = q.mul_scalar(scale)?.matmul(&k.transpose(-2, -1)?)?;
            if causal {
                let mut m = vec![0.0f32; nq * nkv];
                for qi in 0..nq {
                    m[qi * nkv + (past_len + qi + 1).min(nkv)..(qi + 1) * nkv].fill(f32::NEG_INFINITY);
                }
                s = s.add(&Tensor::from_vec(m, [1, 1, nq, nkv])?)?;
            }
            let want = s.softmax(-1)?.matmul(&v)?;
            let want = if out_bnhd { want.transpose(1, 2)?.contiguous()? } else { want };
            assert!(
                got.to_vec::<f32>()?.iter().zip(want.to_vec::<f32>()?).all(|(a, b)| (a - b).abs() < 1e-5)
            );
            grad_check(
                |xs| Tensor::flash_attn_with(&xs[0], &xs[1], &xs[2], scale, causal, past_len, out_bnhd),
                &[q, k, v],
            )?;
        }
        let (b, h, gh, gw, hd) = (2, 2, 2, 3, 8);
        let qkv = Tensor::randn([b, gh * gw, 3 * h * hd], 0.0, 0.8, &mut rng);
        let [wq, wk] = [0, 1].map(|_| Tensor::randn([hd], 1.0, 0.2, &mut rng));
        let [th, tw] = [gh, gw].map(|g| Tensor::randn([g, hd / 4], 0.0, 1.0, &mut rng));
        let (ch, sh, cw, sw) = (th.cos()?, th.sin()?, tw.cos()?, tw.sin()?);
        let r = Some((&ch, &sh, &cw, &sw, gh, gw));
        grad_check(
            |xs| {
                xs[0].fused_qkv_flash_attn(
                    h,
                    true,
                    Some(&xs[1]),
                    Some(&xs[2]),
                    1e-6,
                    1e-6,
                    r,
                    (hd as f32).powf(-0.5),
                    false,
                    true,
                )
            },
            &[qkv, wq, wk],
        )
    }
}
