//! Fused 2-D spatial rotary positional embedding (`Tensor::rope2d`).
//!
//! Rotates the first `D / 2` channels of `[B, H, h * w, D]` by `(cos_h, sin_h)` (`[h, D / 4]`) and the
//! second `D / 2` channels by `(cos_w, sin_w)` (`[w, D / 4]`) in a single pass. Backward rotates the
//! upstream gradient by `-sin` (the exact transpose of the 2-D rotation), and computes exact table gradients
//! whenever any table requires grad.

use super::{grads, with_views_of};
use crate::{CpuStorage, DType, Error, Result, Shape, Storage, Tensor};

fn opt_rope_unsupported<T>(has_f16: bool, r: Result<T>) -> Result<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(Error::NotSupported { .. }) => Ok(None),
        Err(Error::UnsupportedDType { .. } | Error::DTypeMismatch { .. }) if has_f16 => Ok(None),
        Err(e) => Err(e),
    }
}

fn to_f32_detached(t: &Tensor) -> Result<Tensor> {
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
    let (h, q) = cos_h.dims2()?;
    let (w, _) = cos_w.dims2()?;
    let total = x.numel();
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
                    let ch_row = &ch[yi * q..(yi + 1) * q];
                    let sh_row = &sh[yi * q..(yi + 1) * q];
                    for xi in 0..w {
                        let cw_row = &cw[xi * q..(xi + 1) * q];
                        let sw_row = &sw[xi * q..(xi + 1) * q];
                        let off = (yi * w + xi) * d;
                        let src = &src_plane[off..off + d];
                        let out = &mut out_plane[off..off + d];
                        let (s0, s1, s2, s3) =
                            (&src[..q], &src[q..2 * q], &src[2 * q..3 * q], &src[3 * q..4 * q]);
                        let (y01, y23) = out.split_at_mut(2 * q);
                        let (o0, o1) = y01.split_at_mut(q);
                        let (o2, o3) = y23.split_at_mut(q);
                        for j in 0..q {
                            let (a, b_v, c, s) = (s0[j], s1[j], ch_row[j], sh_row[j] * sign);
                            o0[j] = a * c - b_v * s;
                            o1[j] = a * s + b_v * c;
                            let (a, b_v, c, s) = (s2[j], s3[j], cw_row[j], sw_row[j] * sign);
                            o2[j] = a * c - b_v * s;
                            o3[j] = a * s + b_v * c;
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
    let (b, heads, n, d) = x.dims4()?;
    let (h, q) = cos_h.dims2()?;
    let (w, _) = cos_w.dims2()?;
    let dt = x.dtype();
    if x.numel() == 0 {
        return Tensor::zeros_with(x.shape(), dt, x.device());
    }
    crate::with_no_grad(|| {
        let x5 = to_f32_detached(x)?.reshape([b, heads, h, w, d])?;
        let ch = to_f32_detached(cos_h)?.reshape([1, 1, h, 1, q])?;
        let sh_raw = to_f32_detached(sin_h)?.reshape([1, 1, h, 1, q])?;
        let sh = if inverse { sh_raw.neg()? } else { sh_raw };
        let (xy1, xy2) = (x5.narrow(4, 0, q)?, x5.narrow(4, q, q)?);
        let ry1 = xy1.mul(&ch)?.sub(&xy2.mul(&sh)?)?;
        let ry2 = xy1.mul(&sh)?.add(&xy2.mul(&ch)?)?;

        let cw = to_f32_detached(cos_w)?.reshape([1, 1, 1, w, q])?;
        let sw_raw = to_f32_detached(sin_w)?.reshape([1, 1, 1, w, q])?;
        let sw = if inverse { sw_raw.neg()? } else { sw_raw };
        let (xx1, xx2) = (x5.narrow(4, 2 * q, q)?, x5.narrow(4, 3 * q, q)?);
        let rx1 = xx1.mul(&cw)?.sub(&xx2.mul(&sw)?)?;
        let rx2 = xx1.mul(&sw)?.add(&xx2.mul(&cw)?)?;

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
    const OP: &str = "rope2d";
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
        Some(s) => Tensor::wrap(s, x.shape().clone(), OP),
        None => rope2d_composite(x, cos_h, sin_h, cos_w, sin_w, inverse),
    }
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
        if qh != q {
            return Err(Error::ShapeMismatch {
                op: OP,
                lhs: Shape::new(&[h, q]),
                rhs: cos_h.shape().clone(),
            });
        }
        if sin_h.dims() != [h, q] {
            return Err(Error::ShapeMismatch {
                op: OP,
                lhs: Shape::new(&[h, q]),
                rhs: sin_h.shape().clone(),
            });
        }
        if qw != q {
            return Err(Error::ShapeMismatch {
                op: OP,
                lhs: Shape::new(&[w, q]),
                rhs: cos_w.shape().clone(),
            });
        }
        if sin_w.dims() != [w, q] {
            return Err(Error::ShapeMismatch {
                op: OP,
                lhs: Shape::new(&[w, q]),
                rhs: sin_w.shape().clone(),
            });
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
            let (x_req, ch_req, sh_req, cw_req, sw_req) = (
                self.requires_grad(),
                cos_h.requires_grad(),
                sin_h.requires_grad(),
                cos_w.requires_grad(),
                sin_w.requires_grad(),
            );
            let any_tab_req = ch_req || sh_req || cw_req || sw_req;
            let saved_x = any_tab_req.then(|| self.detach());
            let (ch_d, sh_d, cw_d, sw_d) = (cos_h.detach(), sin_h.detach(), cos_w.detach(), sin_w.detach());
            let (x_dt, ch_dt, sh_dt, cw_dt, sw_dt) =
                (self.dtype(), cos_h.dtype(), sin_h.dtype(), cos_w.dtype(), sin_w.dtype());
            move |g| {
                g.check_same_device(&ch_d, OP)?;
                g.check_float(OP)?;
                let dx = x_req
                    .then(|| {
                        let r = rope2d_raw(g, &ch_d, &sh_d, &cw_d, &sw_d, true)?;
                        if r.dtype() == x_dt { Ok(r) } else { r.to_dtype(x_dt) }
                    })
                    .transpose()?;
                if !any_tab_req {
                    return Ok(grads![dx, None, None, None, None]);
                }
                let (dch, dsh, dcw, dsw) = crate::with_no_grad(|| {
                    let x5 = to_f32_detached(saved_x.as_ref().unwrap())?.reshape([b, heads, h, w, d])?;
                    let g5 = to_f32_detached(g)?.reshape([b, heads, h, w, d])?;
                    let cast_t = |t: Tensor, dt: DType| if dt == DType::F32 { Ok(t) } else { t.to_dtype(dt) };
                    let dch = ch_req
                        .then(|| {
                            let (x0, x1) = (x5.narrow(4, 0, q)?, x5.narrow(4, q, q)?);
                            let (g0, g1) = (g5.narrow(4, 0, q)?, g5.narrow(4, q, q)?);
                            cast_t(g0.mul(&x0)?.add(&g1.mul(&x1)?)?.sum([0, 1, 3], false)?, ch_dt)
                        })
                        .transpose()?;
                    let dsh = sh_req
                        .then(|| {
                            let (x0, x1) = (x5.narrow(4, 0, q)?, x5.narrow(4, q, q)?);
                            let (g0, g1) = (g5.narrow(4, 0, q)?, g5.narrow(4, q, q)?);
                            cast_t(g1.mul(&x0)?.sub(&g0.mul(&x1)?)?.sum([0, 1, 3], false)?, sh_dt)
                        })
                        .transpose()?;
                    let dcw = cw_req
                        .then(|| {
                            let (x2, x3) = (x5.narrow(4, 2 * q, q)?, x5.narrow(4, 3 * q, q)?);
                            let (g2, g3) = (g5.narrow(4, 2 * q, q)?, g5.narrow(4, 3 * q, q)?);
                            cast_t(g2.mul(&x2)?.add(&g3.mul(&x3)?)?.sum([0, 1, 2], false)?, cw_dt)
                        })
                        .transpose()?;
                    let dsw = sw_req
                        .then(|| {
                            let (x2, x3) = (x5.narrow(4, 2 * q, q)?, x5.narrow(4, 3 * q, q)?);
                            let (g2, g3) = (g5.narrow(4, 2 * q, q)?, g5.narrow(4, 3 * q, q)?);
                            cast_t(g3.mul(&x2)?.sub(&g2.mul(&x3)?)?.sum([0, 1, 2], false)?, sw_dt)
                        })
                        .transpose()?;
                    Ok::<_, Error>((dch, dsh, dcw, dsw))
                })?;
                Ok(grads![dx, dch, dsh, dcw, dsw])
            }
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use crate::testing::grad_check;

    fn make_tables(h: usize, w: usize, q: usize, rng: &mut Rng) -> (Tensor, Tensor, Tensor, Tensor) {
        let th = Tensor::randn([h, q], 0.0, 1.0, rng);
        let tw = Tensor::randn([w, q], 0.0, 1.0, rng);
        (th.cos().unwrap(), th.sin().unwrap(), tw.cos().unwrap(), tw.sin().unwrap())
    }

    #[test]
    fn rope2d_matches_composite_and_passes_grad_check() -> Result<()> {
        let mut rng = Rng::seed(401);
        for &(b, heads, h, w, d) in &[(2usize, 3usize, 2usize, 3usize, 4usize), (2, 2, 3, 2, 16)] {
            let q = d / 4;
            let x = Tensor::randn([b, heads, h * w, d], 0.0, 1.0, &mut rng);
            let (ch, sh, cw, sw) = make_tables(h, w, q, &mut rng);

            let got = x.rope2d(&ch, &sh, &cw, &sw)?;
            let want = rope2d_composite(&x, &ch, &sh, &cw, &sw, false)?;
            let (gv, wv) = (got.to_vec::<f32>()?, want.to_vec::<f32>()?);
            assert!(gv.iter().zip(&wv).all(|(a, b)| (a - b).abs() < 1e-6), "forward mismatch");

            // Grad check w.r.t. x only (buffer tables).
            grad_check(|xs| xs[0].rope2d(&ch, &sh, &cw, &sw), std::slice::from_ref(&x))?;
            // Grad check w.r.t. all 5 inputs (x + cos/sin tables).
            grad_check(
                |xs| xs[0].rope2d(&xs[1], &xs[2], &xs[3], &xs[4]),
                &[x.clone(), ch.clone(), sh.clone(), cw.clone(), sw.clone()],
            )?;
            // F16 tables with F32 x on CPU.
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

        // Non-contiguous x and narrowed tables.
        let x_nc = Tensor::randn([2, 6, 3, 8], 0.0, 1.0, &mut rng).transpose(1, 2)?;
        let (ch_big, sh_big, cw_big, sw_big) = make_tables(5, 6, 2, &mut rng);
        let (ch, sh, cw, sw) = (
            ch_big.narrow(0, 1, 2)?,
            sh_big.narrow(0, 1, 2)?,
            cw_big.narrow(0, 2, 3)?,
            sw_big.narrow(0, 2, 3)?,
        );
        let got = x_nc.rope2d(&ch, &sh, &cw, &sw)?;
        let want = rope2d_composite(&x_nc, &ch, &sh, &cw, &sw, false)?;
        assert!(got.to_vec::<f32>()?.iter().zip(want.to_vec::<f32>()?).all(|(a, b)| (a - b).abs() < 1e-6));
        grad_check(|xs| xs[0].transpose(1, 2)?.rope2d(&ch, &sh, &cw, &sw), &[x_nc.transpose(1, 2)?])?;

        // Empty batch.
        let empty = Tensor::zeros([0, 2, 6, 8]).requires_grad_();
        let ey = empty.rope2d(&ch, &sh, &cw, &sw)?;
        assert_eq!(ey.dims(), &[0, 2, 6, 8]);
        let egr = ey.backward_with(&Tensor::zeros([0, 2, 6, 8]))?;
        assert_eq!(egr.get(&empty).unwrap().dims(), &[0, 2, 6, 8]);

        // Validation errors.
        assert!(Tensor::zeros([2, 6, 8]).rope2d(&ch, &sh, &cw, &sw).is_err());
        assert!(Tensor::zeros([1, 1, 6, 6]).rope2d(&ch, &sh, &cw, &sw).is_err());
        assert!(Tensor::zeros([1, 1, 5, 8]).rope2d(&ch, &sh, &cw, &sw).is_err());
        assert!(Tensor::zeros([1, 1, 6, 8]).rope2d(&Tensor::zeros([2, 3]), &sh, &cw, &sw).is_err());
        Ok(())
    }
}
