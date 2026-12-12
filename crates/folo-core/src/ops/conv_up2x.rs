//! Algebraically exact 4-quadrant `Upsample2x + Conv3x3` ([`Tensor::conv2d_up2x`]) and fused
//! residual-epilogue convolution ([`Tensor::conv2d_add`]), both with full autograd and AMP autocast.

use smallvec::SmallVec;

use super::{check_shape_eq, conv_bias_grad, grads, opt_unsupported, save_conv_inputs, with_views_of};
use crate::autocast::casts;
use crate::backend::Conv2dParams;
use crate::{DType, Error, Result, Shape, Storage, Tensor, no_grad};

const CONV3X3_P1: Conv2dParams =
    Conv2dParams { stride: [1, 1], padding: [1, 1], dilation: [1, 1], groups: 1 };

fn check_conv2d_up2x(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Shape> {
    const OP: &str = "conv2d_up2x";
    x.check_float(OP)?;
    weight.check_float_like(x, OP)?;
    x.check_same_device(weight, OP)?;
    let (n, c, h, w) = x.check_nchw(OP)?;
    let (o, ci, kh, kw) =
        weight.dims4().map_err(|_| Error::invalid_shape(OP, weight.shape(), "weight must be OIHW"))?;
    if kh != 3 || kw != 3 {
        return Err(Error::invalid_shape(OP, weight.shape(), "conv2d_up2x requires a 3x3 weight"));
    }
    if ci != c {
        return Err(Error::ShapeMismatch { op: OP, lhs: x.shape().clone(), rhs: weight.shape().clone() });
    }
    if let Some(b) = bias {
        b.check_float_like(x, OP)?;
        x.check_same_device(b, OP)?;
        if b.dims() != [o] {
            return Err(Error::ShapeMismatch { op: OP, lhs: weight.shape().clone(), rhs: b.shape().clone() });
        }
    }
    let Some((oh, ow)) = h
        .checked_mul(2)
        .zip(w.checked_mul(2))
        .filter(|&(oh, ow)| [o, oh, ow].iter().try_fold(n, |a, &b| a.checked_mul(b)).is_some())
    else {
        return Err(Error::invalid_arg(OP, format!("output [{h}x2, {w}x2] overflows usize")));
    };
    Ok(Shape::new(&[n, o, oh, ow]))
}

fn conv2d_up2x_fwd_raw(x: &Tensor, w: &Tensor, bias: Option<&Tensor>, out_shape: &Shape) -> Result<Tensor> {
    const OP: &str = "conv2d_up2x";
    let (n, c, h, wi) = x.dims4()?;
    let o = w.dims()[0];
    if n == 0 || o == 0 || h == 0 || wi == 0 {
        return Tensor::zeros_with(out_shape, x.dtype(), x.device());
    }
    if c == 0 {
        return crate::with_no_grad(|| match bias {
            Some(b) => b.reshape([1, o, 1, 1])?.broadcast_to(out_shape)?.contiguous(),
            None => Tensor::zeros_with(out_shape, x.dtype(), x.device()),
        });
    }
    let be = x.backend()?;
    let opt = opt_unsupported(match bias {
        Some(bt) => with_views_of([x, w, bt], |[xv, wv, bv]| be.conv2d_up2x(xv, wv, Some(bv))),
        None => with_views_of([x, w], |[xv, wv]| be.conv2d_up2x(xv, wv, None)),
    })?;
    if let Some(s) = opt {
        return Tensor::wrap(s, out_shape.clone(), OP);
    }
    crate::with_no_grad(|| x.upsample_nearest2d(2)?.conv2d_with(w, bias, &CONV3X3_P1))
}

fn conv2d_up2x_bwd_in(g: &Tensor, w: &Tensor, x_shape: &Shape) -> Result<Tensor> {
    const OP: &str = "conv2d_up2x_backward_input";
    let [n, c, h, wi] = *x_shape.dims() else { unreachable!() };
    if x_shape.numel() == 0 || w.dims()[0] == 0 {
        return Tensor::zeros_with(x_shape, g.dtype(), g.device());
    }
    let be = g.backend()?;
    if let Some(s) =
        opt_unsupported(with_views_of([g, w], |[gv, wv]| be.conv2d_up2x_backward_input(gv, wv, x_shape)))?
    {
        return Tensor::wrap(s, x_shape.clone(), OP);
    }
    let up_shape = Shape::new(&[n, c, h * 2, wi * 2]);
    let s_up = with_views_of([g, w], |[gv, wv]| be.conv2d_backward_input(gv, wv, &up_shape, &CONV3X3_P1))?;
    let g_up = Tensor::wrap(s_up, up_shape, "conv2d_backward_input")?;
    Tensor::wrap(
        g_up.with_view(|gv| be.upsample_nearest2d_backward(gv, [2, 2]))?,
        x_shape.clone(),
        "upsample_nearest2d_backward",
    )
}

fn conv2d_up2x_bwd_w(
    x: &Tensor,
    g: &Tensor,
    w_shape: &Shape,
    out_dtype: DType,
    autocast: bool,
) -> Result<Tensor> {
    const OP: &str = "conv2d_up2x_backward_weight";
    if w_shape.numel() == 0 || x.numel() == 0 || g.numel() == 0 {
        return Tensor::zeros_with(w_shape, out_dtype, x.device());
    }
    let be = g.backend()?;
    if let Some(s) = opt_unsupported(with_views_of([x, g], |[xv, gv]| {
        be.conv2d_up2x_backward_weight_as(xv, gv, w_shape, out_dtype)
    }))? {
        return Tensor::wrap(s, w_shape.clone(), OP);
    }
    let x_up = x.upsample_nearest2d(2)?;
    let s = with_views_of([&x_up, g], |[xv, gv]| {
        if autocast || out_dtype != x_up.dtype() {
            be.conv2d_backward_weight_as(xv, gv, w_shape, &CONV3X3_P1, out_dtype)
        } else {
            be.conv2d_backward_weight(xv, gv, w_shape, &CONV3X3_P1)
        }
    })?;
    Tensor::wrap(s, w_shape.clone(), OP)
}

fn conv2d_up2x_finish(
    out: Tensor,
    x: &Tensor,
    w16: Option<Tensor>,
    weight: &Tensor,
    bias: Option<&Tensor>,
) -> Tensor {
    let mut inputs: SmallVec<[&Tensor; 3]> = smallvec::smallvec![x, weight];
    inputs.extend(bias);
    if !Tensor::needs_track(&inputs) {
        return out;
    }
    let autocast = w16.is_some();
    let (saved, xs, w_in) = save_conv_inputs(x, w16, weight, x.requires_grad(), weight.requires_grad(), true);
    let (x_shape, w_shape, w_dtype) = (x.shape().clone(), weight.shape().clone(), weight.dtype());
    let bias_info = bias.map(|b| (b.requires_grad(), b.dtype()));
    out.track_only_saved("conv2d_up2x", &inputs, saved, move |g| {
        let g = &g.contiguous()?;
        let gx = w_in.as_ref().map(|w| conv2d_up2x_bwd_in(g, w, &x_shape)).transpose()?;
        let gw = xs.as_ref().map(|x| conv2d_up2x_bwd_w(x, g, &w_shape, w_dtype, autocast)).transpose()?;
        let mut gs = grads![gx, gw];
        if let Some((b_req, bd)) = bias_info {
            gs.push(conv_bias_grad(g, w_shape.dims()[0], b_req, bd, autocast)?);
        }
        Ok(gs)
    })
}

fn conv2d_add_kernel(
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    res: &Tensor,
    p: &Conv2dParams,
) -> Result<Option<Storage>> {
    let be = x.backend()?;
    opt_unsupported(match bias {
        Some(bt) => with_views_of([x, w, bt, res], |[xv, wv, bv, rv]| be.conv2d_add(xv, wv, Some(bv), rv, p)),
        None => with_views_of([x, w, res], |[xv, wv, rv]| be.conv2d_add(xv, wv, None, rv, p)),
    })
}

fn conv2d_add_finish(
    out: Tensor,
    x: &Tensor,
    w16: Option<Tensor>,
    weight: &Tensor,
    res: &Tensor,
    bias: Option<&Tensor>,
    p: Conv2dParams,
) -> Tensor {
    let mut inputs: SmallVec<[&Tensor; 4]> = smallvec::smallvec![x, weight, res];
    inputs.extend(bias);
    if !Tensor::needs_track(&inputs) {
        return out;
    }
    let (res_req, autocast) = (res.requires_grad(), w16.is_some());
    let (saved, xs, w_in) = save_conv_inputs(x, w16, weight, x.requires_grad(), weight.requires_grad(), true);
    let (x_shape, w_shape, w_dtype) = (x.shape().clone(), weight.shape().clone(), weight.dtype());
    let bias_info = bias.map(|b| (b.requires_grad(), b.dtype()));
    out.track_only_saved("conv2d_add", &inputs, saved, move |g| {
        let g = &g.contiguous()?;
        let be = g.backend()?;
        let gx = w_in
            .as_ref()
            .map(|w| {
                if x_shape.numel() == 0 || g.numel() == 0 {
                    Tensor::zeros_with(&x_shape, g.dtype(), g.device())
                } else {
                    Tensor::wrap(
                        with_views_of([g, w], |[gv, wv]| be.conv2d_backward_input(gv, wv, &x_shape, &p))?,
                        x_shape.clone(),
                        "conv2d_backward_input",
                    )
                }
            })
            .transpose()?;
        let gw = xs
            .as_ref()
            .map(|x| {
                if w_shape.numel() == 0 || x.numel() == 0 || g.numel() == 0 {
                    Tensor::zeros_with(&w_shape, w_dtype, g.device())
                } else {
                    let s = with_views_of([x, g], |[xv, gv]| {
                        if autocast {
                            be.conv2d_backward_weight_as(xv, gv, &w_shape, &p, w_dtype)
                        } else {
                            be.conv2d_backward_weight(xv, gv, &w_shape, &p)
                        }
                    })?;
                    Tensor::wrap(s, w_shape.clone(), "conv2d_backward_weight")
                }
            })
            .transpose()?;
        let mut gs = grads![gx, gw, res_req.then(|| g.clone())];
        if let Some((b_req, bd)) = bias_info {
            gs.push(conv_bias_grad(g, w_shape.dims()[0], b_req, bd, autocast)?);
        }
        Ok(gs)
    })
}

impl Tensor {
    /// Algebraically exact 4-quadrant `Conv3x3(Upsample2x(self), weight, bias)` (`stride=1, pad=1, dilation=1, groups=1`).
    ///
    /// Maps coarse `[B, C_in, H, W]` with `[C_out, C_in, 3, 3]` weight and optional `[C_out]` bias to
    /// `[B, C_out, 2*H, 2*W]`, saving only coarse `self` on the autograd tape and cutting MACs 2.25× on GPU.
    pub fn conv2d_up2x(&self, weight: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
        const OP: &str = "conv2d_up2x";
        if casts(self) || casts(weight) || bias.is_some_and(casts) {
            for t in [self, weight].into_iter().chain(bias) {
                t.check_float(OP)?;
                self.check_same_device(t, OP)?;
            }
            let x = self.to_dtype(DType::F16)?;
            let (w16, b16) = crate::with_no_grad(|| {
                Ok::<_, Error>((weight.to_f16_cached()?, bias.map(Tensor::to_f16_cached).transpose()?))
            })?;
            let shape = check_conv2d_up2x(&x, &w16, b16.as_ref())?;
            let out = conv2d_up2x_fwd_raw(&x, &w16, b16.as_ref(), &shape)?;
            return Ok(conv2d_up2x_finish(out, &x, Some(w16), weight, bias));
        }
        let shape = check_conv2d_up2x(self, weight, bias)?;
        let out = conv2d_up2x_fwd_raw(self, weight, bias, &shape)?;
        Ok(conv2d_up2x_finish(out, self, None, weight, bias))
    }

    /// Fused `conv2d_with(self, weight, bias, p) + residual` (adds `residual` in F32 registers on GPU before
    /// final F16 store, with zero extra backward kernels).
    pub fn conv2d_add(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        residual: &Tensor,
        p: &Conv2dParams,
    ) -> Result<Tensor> {
        const OP: &str = "conv2d_add";
        let autocast = casts(self) || casts(weight) || casts(residual) || bias.is_some_and(casts);
        let (x_buf, res_buf, w16, b16) = if autocast {
            for t in [self, weight, residual].into_iter().chain(bias) {
                t.check_float(OP)?;
                self.check_same_device(t, OP)?;
            }
            let (x, res) = (self.to_dtype(DType::F16)?, residual.to_dtype(DType::F16)?);
            let (w16, b16) = {
                let _g = no_grad();
                (weight.to_f16_cached()?, bias.map(Tensor::to_f16_cached).transpose()?)
            };
            (Some(x), Some(res), Some(w16), b16)
        } else {
            (None, None, None, None)
        };
        let (x, res) = (x_buf.as_ref().unwrap_or(self), res_buf.as_ref().unwrap_or(residual));
        let (w_run, b_run) = if autocast { (w16.as_ref().unwrap(), b16.as_ref()) } else { (weight, bias) };
        let shape = x.check_conv2d(w_run, b_run, p)?;
        if !autocast {
            res.check_float_like(x, OP)?;
            x.check_same_device(res, OP)?;
        }
        check_shape_eq(OP, &shape, res.shape())?;
        if shape.numel() == 0 {
            let out = Tensor::zeros_with(&shape, x.dtype(), x.device())?;
            return Ok(conv2d_add_finish(out, x, w16, weight, res, bias, *p));
        }
        if x.dims()[1] > 0
            && let Some(s) = conv2d_add_kernel(x, w_run, b_run, res, p)?
        {
            let out = Tensor::wrap(s, shape, OP)?;
            return Ok(conv2d_add_finish(out, x, w16, weight, res, bias, *p));
        }
        if autocast && !casts(weight) && bias.is_some_and(casts) {
            let b_fb = bias.map(|b| b.to_dtype(DType::F16)).transpose()?;
            return x.conv2d_with(weight, b_fb.as_ref(), p)?.add(res);
        }
        x.conv2d_with(weight, bias, p)?.add(res)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use super::*;
    use crate::backend::UnaryOp;
    use crate::ops::test_mock::{MockF16Backend, assert_close};
    use crate::rng::Rng;
    use crate::testing::grad_check;
    use crate::{Device, with_autocast};

    #[test]
    fn conv2d_up2x_cpu_parity_grad_check_and_edge_cases() -> Result<()> {
        let mut rng = Rng::seed(701);
        for &(b, ci, co, h, w, with_bias) in
            &[(1, 3, 4, 1, 1, true), (2, 4, 5, 2, 2, false), (2, 5, 6, 3, 5, true), (1, 8, 4, 4, 4, true)]
        {
            let (x, wt) = (
                Tensor::randn([b, ci, h, w], 0.0, 0.7, &mut rng),
                Tensor::randn([co, ci, 3, 3], 0.0, 0.4, &mut rng),
            );
            let bi = with_bias.then(|| Tensor::randn([co], 0.0, 0.3, &mut rng));
            let got = x.conv2d_up2x(&wt, bi.as_ref())?;
            let want = x.upsample_nearest2d(2)?.conv2d_with(&wt, bi.as_ref(), &CONV3X3_P1)?;
            assert_eq!(got.dims(), want.dims());
            assert_close(&got, &want, 1e-5, "up2x");
            if let Some(ref bv) = bi {
                grad_check(|xs| xs[0].conv2d_up2x(&xs[1], Some(&xs[2])), &[x, wt, bv.clone()])?;
            } else {
                grad_check(|xs| xs[0].conv2d_up2x(&xs[1], None), &[x, wt])?;
            }
        }

        let (x0, w0, b0) = (
            Tensor::zeros([0, 3, 4, 4]).requires_grad_(),
            Tensor::randn([4, 3, 3, 3], 0.0, 0.3, &mut rng).requires_grad_(),
            Tensor::randn([4], 0.0, 0.3, &mut rng).requires_grad_(),
        );
        let y0 = x0.conv2d_up2x(&w0, Some(&b0))?;
        let g0 = y0.backward_with(&Tensor::zeros([0, 4, 8, 8]))?;
        assert_eq!(
            (y0.dims(), g0.get(&w0).unwrap().to_vec::<f32>()?, g0.get(&b0).unwrap().to_vec::<f32>()?),
            (&[0, 4, 8, 8][..], vec![0.0; 108], vec![0.0; 4])
        );

        let (xc, wc, bc) = (
            Tensor::zeros([2, 0, 3, 3]).requires_grad_(),
            Tensor::zeros([4, 0, 3, 3]).requires_grad_(),
            Tensor::randn([4], 0.0, 0.5, &mut rng).requires_grad_(),
        );
        let yc = xc.conv2d_up2x(&wc, Some(&bc))?;
        assert_eq!(
            (yc.dims(), yc.sum_all()?.backward()?.get(&bc).unwrap().to_vec::<f32>()?),
            (&[2, 4, 6, 6][..], vec![72.0; 4])
        );

        let (xm, wm) = (
            Tensor::randn([1, 2, 2, 2], 0.0, 0.5, &mut rng).requires_grad_(),
            Tensor::randn([2, 2, 3, 3], 0.0, 0.5, &mut rng).requires_grad_(),
        );
        let ym = xm.conv2d_up2x(&wm, None)?;
        crate::with_no_grad(|| xm.add_assign(&Tensor::ones([1, 2, 2, 2])))?;
        assert!(matches!(ym.sum_all()?.backward(), Err(Error::ModifiedInPlace { .. })));
        assert!(Tensor::ones([1, 2, 2, 2]).conv2d_up2x(&Tensor::ones([2, 2, 1, 1]), None).is_err());
        Ok(())
    }

    #[test]
    fn conv2d_add_cpu_parity_grad_check_and_aliasing() -> Result<()> {
        let mut rng = Rng::seed(702);
        let (x, w, b, res) = (
            Tensor::randn([2, 4, 5, 5], 0.0, 0.6, &mut rng),
            Tensor::randn([4, 4, 3, 3], 0.0, 0.4, &mut rng),
            Tensor::randn([4], 0.0, 0.3, &mut rng),
            Tensor::randn([2, 4, 5, 5], 0.0, 0.6, &mut rng),
        );
        assert_close(
            &x.conv2d_add(&w, Some(&b), &res, &CONV3X3_P1)?,
            &x.conv2d_with(&w, Some(&b), &CONV3X3_P1)?.add(&res)?,
            1e-5,
            "conv2d_add",
        );
        grad_check(
            |xs| xs[0].conv2d_add(&xs[1], Some(&xs[2]), &xs[3], &CONV3X3_P1),
            &[x.clone(), w.clone(), b, res],
        )?;
        grad_check(|xs| xs[0].conv2d_add(&xs[1], None, &xs[0], &CONV3X3_P1), &[x, w])?;
        Ok(())
    }

    #[test]
    fn conv2d_act_cat_and_add_amp_fallback_regression() -> Result<()> {
        let dev = Device::Gpu(50);
        let casts_to_f16 = MockF16Backend::register(dev)?;
        let mut rng = Rng::seed(703);
        let lift = |t: &Tensor, f16: bool| -> Result<Tensor> {
            let d = t.to_device(dev)?;
            Ok((if f16 { d.to_dtype(DType::F16)? } else { d }).detach().requires_grad_())
        };

        // 1. conv2d_act_cat AMP training fallback: mixed F16/F32 with 5 branches (xs.len() > 4).
        let xs_cpu: Vec<Tensor> = (0..5).map(|_| Tensor::randn([1, 2, 4, 4], 0.0, 0.4, &mut rng)).collect();
        let (w_cpu, b_cpu, go_cpu) = (
            Tensor::randn([4, 10, 3, 3], 0.0, 0.25, &mut rng),
            Tensor::randn([4], 0.0, 0.2, &mut rng),
            Tensor::randn([1, 4, 4, 4], 0.0, 0.3, &mut rng),
        );
        let xs_ref: Vec<Tensor> = xs_cpu.iter().map(|t| t.detach().requires_grad_()).collect();
        let (w_ref, b_ref) = (w_cpu.detach().requires_grad_(), b_cpu.detach().requires_grad_());
        let y_ref = Tensor::cat(&xs_ref.iter().collect::<Vec<_>>(), 1)?
            .conv2d_with(&w_ref, Some(&b_ref), &CONV3X3_P1)?
            .sigmoid()?;
        let g_ref = y_ref.backward_with(&go_cpu)?;

        let xs_mix: Vec<Tensor> =
            xs_cpu.iter().enumerate().map(|(i, t)| lift(t, i % 2 == 0)).collect::<Result<_>>()?;
        let (w_d, b_d) = (lift(&w_cpu, false)?, lift(&b_cpu, false)?);
        let y_mix = with_autocast(true, || {
            Tensor::conv2d_act_cat(
                &xs_mix.iter().collect::<Vec<_>>(),
                &w_d,
                Some(&b_d),
                &CONV3X3_P1,
                Some(UnaryOp::Sigmoid),
            )
        })?;
        assert_eq!(y_mix.dtype(), DType::F16);
        assert_close(&y_mix, &y_ref, 2e-2, "cat AMP mixed fwd");
        let g_mix = y_mix.backward_with(&go_cpu.to_device(dev)?.to_dtype(DType::F16)?)?;
        for (xd, xr) in xs_mix.iter().zip(&xs_ref) {
            assert_eq!(g_mix.get(xd).unwrap().dtype(), xd.dtype());
            assert_close(g_mix.get(xd).unwrap(), g_ref.get(xr).unwrap(), 3e-2, "cat AMP mixed dx");
        }
        for (p, r) in [(&w_d, &w_ref), (&b_d, &b_ref)] {
            assert_eq!(g_mix.get(p).unwrap().dtype(), DType::F32);
            assert_close(g_mix.get(p).unwrap(), g_ref.get(r).unwrap(), 3e-2, "cat AMP mixed dp");
        }

        // 2. All-F32 5-branch does not double-cast inputs.
        let xs_f32: Vec<Tensor> = xs_cpu.iter().map(|t| lift(t, false)).collect::<Result<_>>()?;
        let (w_d2, b_d2) = (lift(&w_cpu, false)?, lift(&b_cpu, false)?);
        casts_to_f16.store(0, Ordering::Relaxed);
        let y_f32 = with_autocast(true, || {
            Tensor::conv2d_act_cat(
                &xs_f32.iter().collect::<Vec<_>>(),
                &w_d2,
                Some(&b_d2),
                &CONV3X3_P1,
                Some(UnaryOp::Sigmoid),
            )
        })?;
        assert_eq!((y_f32.dtype(), casts_to_f16.load(Ordering::Relaxed)), (DType::F16, 7));

        // 3. Non-contiguous branch + F16 weight + F32 bias.
        let (a_c, b_c, w2_c, bi2_c, go2_c) = (
            Tensor::randn([1, 2, 4, 4], 0.0, 0.4, &mut rng),
            Tensor::randn([1, 2, 4, 4], 0.0, 0.4, &mut rng),
            Tensor::randn([3, 4, 3, 3], 0.0, 0.25, &mut rng),
            Tensor::randn([3], 0.0, 0.2, &mut rng),
            Tensor::randn([1, 3, 4, 4], 0.0, 0.3, &mut rng),
        );
        let (ar, br, w2r, bi2r) = (
            a_c.detach().requires_grad_(),
            b_c.detach().requires_grad_(),
            w2_c.detach().requires_grad_(),
            bi2_c.detach().requires_grad_(),
        );
        let y2_ref = Tensor::cat(&[&ar, &br.transpose(2, 3)?], 1)?
            .conv2d_with(&w2r, Some(&bi2r), &CONV3X3_P1)?
            .tanh()?;
        let g2_ref = y2_ref.backward_with(&go2_c)?;
        let (a_d, b_dt, w2_d, bi2_d) =
            (lift(&a_c, true)?, lift(&b_c, false)?, lift(&w2_c, true)?, lift(&bi2_c, false)?);
        let b_nc = b_dt.transpose(2, 3)?;
        let y2_d = with_autocast(true, || {
            Tensor::conv2d_act_cat(&[&a_d, &b_nc], &w2_d, Some(&bi2_d), &CONV3X3_P1, Some(UnaryOp::Tanh))
        })?;
        assert_eq!(y2_d.dtype(), DType::F16);
        assert_close(&y2_d, &y2_ref, 2e-2, "cat AMP non-contig fwd");
        let g2_d = y2_d.backward_with(&go2_c.to_device(dev)?.to_dtype(DType::F16)?)?;
        assert_eq!(
            (
                g2_d.get(&a_d).unwrap().dtype(),
                g2_d.get(&b_dt).unwrap().dtype(),
                g2_d.get(&w2_d).unwrap().dtype(),
                g2_d.get(&bi2_d).unwrap().dtype()
            ),
            (DType::F16, DType::F32, DType::F16, DType::F32)
        );
        assert_close(g2_d.get(&bi2_d).unwrap(), g2_ref.get(&bi2r).unwrap(), 3e-2, "cat AMP non-contig db");

        // 4. conv2d_add AMP fallback: depthwise (groups > 1) with F16 x/w/res and F32 bias.
        let p_dw = Conv2dParams { stride: [1, 1], padding: [1, 1], dilation: [1, 1], groups: 4 };
        let (xd_c, wd_c, bd_c, rd_c, god_c) = (
            Tensor::randn([2, 4, 4, 4], 0.0, 0.5, &mut rng),
            Tensor::randn([4, 1, 3, 3], 0.0, 0.3, &mut rng),
            Tensor::randn([4], 0.0, 0.25, &mut rng),
            Tensor::randn([2, 4, 4, 4], 0.0, 0.5, &mut rng),
            Tensor::randn([2, 4, 4, 4], 0.0, 0.3, &mut rng),
        );
        let (xdr, wdr, bdr, rdr) = (
            xd_c.detach().requires_grad_(),
            wd_c.detach().requires_grad_(),
            bd_c.detach().requires_grad_(),
            rd_c.detach().requires_grad_(),
        );
        let yd_ref = xdr.conv2d_with(&wdr, Some(&bdr), &p_dw)?.add(&rdr)?;
        let gd_ref = yd_ref.backward_with(&god_c)?;
        let (x_f16, w_f16, b_f32, r_f16) =
            (lift(&xd_c, true)?, lift(&wd_c, true)?, lift(&bd_c, false)?, lift(&rd_c, true)?);
        let y_dw = with_autocast(true, || x_f16.conv2d_add(&w_f16, Some(&b_f32), &r_f16, &p_dw))?;
        assert_eq!(y_dw.dtype(), DType::F16);
        assert_close(&y_dw, &yd_ref, 2e-2, "conv2d_add AMP dw fwd");
        let g_dw = y_dw.backward_with(&god_c.to_device(dev)?.to_dtype(DType::F16)?)?;
        for (p, r, dt) in [
            (&x_f16, &xdr, DType::F16),
            (&w_f16, &wdr, DType::F16),
            (&b_f32, &bdr, DType::F32),
            (&r_f16, &rdr, DType::F16),
        ] {
            assert_eq!(g_dw.get(p).unwrap().dtype(), dt);
            assert_close(g_dw.get(p).unwrap(), gd_ref.get(r).unwrap(), 3e-2, "conv2d_add AMP dw grad");
        }

        // 5. All-F32 depthwise does not double-cast x or residual.
        let (x_f32, w_f32, b_f32_2, r_f32) =
            (lift(&xd_c, false)?, lift(&wd_c, false)?, lift(&bd_c, false)?, lift(&rd_c, false)?);
        casts_to_f16.store(0, Ordering::Relaxed);
        let y_dw_f32 = with_autocast(true, || x_f32.conv2d_add(&w_f32, Some(&b_f32_2), &r_f32, &p_dw))?;
        assert_eq!((y_dw_f32.dtype(), casts_to_f16.load(Ordering::Relaxed)), (DType::F16, 4));
        Ok(())
    }
}
