//! Algebraically exact 4-quadrant `Upsample2x + Conv3x3` ([`Tensor::conv2d_up2x`]) and fused
//! residual-epilogue convolution ([`Tensor::conv2d_add`]), both with full autograd and AMP autocast.

use std::sync::Arc;

use smallvec::SmallVec;

use super::{check_shape_eq, grads, opt_unsupported, with_views_of};
use crate::autocast::casts;
use crate::backend::Conv2dParams;
use crate::{DType, Error, Result, Shape, Storage, Tensor, no_grad};

const CONV3X3_P1: Conv2dParams =
    Conv2dParams { stride: [1, 1], padding: [1, 1], dilation: [1, 1], groups: 1 };

fn push_unique_cell(saved: &mut SmallVec<[(Arc<crate::storage::StorageCell>, u64); 2]>, t: &Tensor) {
    if !saved.iter().any(|(c, _)| Arc::ptr_eq(c, t.cell())) {
        saved.push(t.saved_cell());
    }
}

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
        return Err(Error::invalid_arg(OP, format!("output [{}x2, {}x2] overflows usize", h, w)));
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
    let (n, c, h, wi) = (x_shape.dims()[0], x_shape.dims()[1], x_shape.dims()[2], x_shape.dims()[3]);
    let o = w.dims()[0];
    if x_shape.numel() == 0 || o == 0 {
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
    let s_x = g_up.with_view(|gv| be.upsample_nearest2d_backward(gv, [2, 2]))?;
    Tensor::wrap(s_x, x_shape.clone(), "upsample_nearest2d_backward")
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
    let (x_req, w_req, autocast) = (x.requires_grad(), weight.requires_grad(), w16.is_some());
    let mut saved = SmallVec::new();
    let xs = w_req.then(|| {
        let d = x.detach();
        push_unique_cell(&mut saved, &d);
        d
    });
    let w_in = x_req.then(|| {
        let d = w16.unwrap_or_else(|| weight.detach());
        push_unique_cell(&mut saved, &d);
        if autocast {
            push_unique_cell(&mut saved, weight);
        }
        d
    });
    let (x_shape, w_shape, w_dtype) = (x.shape().clone(), weight.shape().clone(), weight.dtype());
    let bias_info = bias.map(|b| (b.requires_grad(), b.dtype()));
    out.track_only_saved("conv2d_up2x", &inputs, saved, move |g| {
        let g = &g.contiguous()?;
        let gx = w_in.as_ref().map(|w| conv2d_up2x_bwd_in(g, w, &x_shape)).transpose()?;
        let gw = xs.as_ref().map(|x| conv2d_up2x_bwd_w(x, g, &w_shape, w_dtype, autocast)).transpose()?;
        let mut gs = grads![gx, gw];
        if let Some((b_req, bd)) = bias_info {
            let gb = b_req
                .then(|| {
                    if g.numel() == 0 {
                        Tensor::zeros_with([w_shape.dims()[0]], bd, g.device())
                    } else if autocast {
                        g.reduce_sum_as([0, 2, 3], false, bd)
                    } else {
                        g.sum([0, 2, 3], false)
                    }
                })
                .transpose()?;
            gs.push(gb);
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
    let (x_req, w_req, res_req, autocast) =
        (x.requires_grad(), weight.requires_grad(), res.requires_grad(), w16.is_some());
    let mut saved = SmallVec::new();
    let xs = w_req.then(|| {
        let d = x.detach();
        push_unique_cell(&mut saved, &d);
        d
    });
    let w_in = x_req.then(|| {
        let d = w16.unwrap_or_else(|| weight.detach());
        push_unique_cell(&mut saved, &d);
        if autocast {
            push_unique_cell(&mut saved, weight);
        }
        d
    });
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
                    let s = with_views_of([g, w], |[gv, wv]| be.conv2d_backward_input(gv, wv, &x_shape, &p))?;
                    Tensor::wrap(s, x_shape.clone(), "conv2d_backward_input")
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
        let gres = res_req.then(|| g.clone());
        let mut gs = grads![gx, gw, gres];
        if let Some((b_req, bd)) = bias_info {
            let gb = b_req
                .then(|| {
                    if g.numel() == 0 {
                        Tensor::zeros_with([w_shape.dims()[0]], bd, g.device())
                    } else if autocast {
                        g.reduce_sum_as([0, 2, 3], false, bd)
                    } else {
                        g.sum([0, 2, 3], false)
                    }
                })
                .transpose()?;
            gs.push(gb);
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
            let (w16, b16) = {
                let _g = no_grad();
                (weight.to_f16_cached()?, bias.map(Tensor::to_f16_cached).transpose()?)
            };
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
        if casts(self) || casts(weight) || casts(residual) || bias.is_some_and(casts) {
            for t in [self, weight, residual].into_iter().chain(bias) {
                t.check_float(OP)?;
                self.check_same_device(t, OP)?;
            }
            let x = self.to_dtype(DType::F16)?;
            let res = residual.to_dtype(DType::F16)?;
            let (w16, b16) = {
                let _g = no_grad();
                (weight.to_f16_cached()?, bias.map(Tensor::to_f16_cached).transpose()?)
            };
            let shape = x.check_conv2d(&w16, b16.as_ref(), p)?;
            check_shape_eq(OP, &shape, res.shape())?;
            let c_in = x.dims()[1];
            if shape.numel() == 0 {
                let out = Tensor::zeros_with(&shape, DType::F16, x.device())?;
                return Ok(conv2d_add_finish(out, &x, Some(w16), weight, &res, bias, *p));
            }
            if c_in > 0
                && let Some(s) = conv2d_add_kernel(&x, &w16, b16.as_ref(), &res, p)?
            {
                let out = Tensor::wrap(s, shape, OP)?;
                return Ok(conv2d_add_finish(out, &x, Some(w16), weight, &res, bias, *p));
            }
            let y = self.conv2d_with(weight, bias, p)?;
            let r = if residual.dtype() == y.dtype() {
                residual.clone()
            } else {
                residual.to_dtype(y.dtype())?
            };
            return y.add(&r);
        }
        let shape = self.check_conv2d(weight, bias, p)?;
        residual.check_float_like(self, OP)?;
        self.check_same_device(residual, OP)?;
        check_shape_eq(OP, &shape, residual.shape())?;
        let c_in = self.dims()[1];
        if shape.numel() == 0 {
            let out = Tensor::zeros_with(&shape, self.dtype(), self.device())?;
            return Ok(conv2d_add_finish(out, self, None, weight, residual, bias, *p));
        }
        if c_in > 0
            && let Some(s) = conv2d_add_kernel(self, weight, bias, residual, p)?
        {
            let out = Tensor::wrap(s, shape, OP)?;
            return Ok(conv2d_add_finish(out, self, None, weight, residual, bias, *p));
        }
        self.conv2d_with(weight, bias, p)?.add(residual)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use crate::testing::grad_check;

    #[test]
    fn conv2d_up2x_cpu_parity_grad_check_and_edge_cases() -> Result<()> {
        let mut rng = Rng::seed(701);
        for &(b, ci, co, h, w, with_bias) in
            &[(1, 3, 4, 1, 1, true), (2, 4, 5, 2, 2, false), (2, 5, 6, 3, 5, true), (1, 8, 4, 4, 4, true)]
        {
            let x = Tensor::randn([b, ci, h, w], 0.0, 0.7, &mut rng);
            let wt = Tensor::randn([co, ci, 3, 3], 0.0, 0.4, &mut rng);
            let bi = with_bias.then(|| Tensor::randn([co], 0.0, 0.3, &mut rng));

            let got = x.conv2d_up2x(&wt, bi.as_ref())?;
            let want = x.upsample_nearest2d(2)?.conv2d_with(&wt, bi.as_ref(), &CONV3X3_P1)?;
            assert_eq!(got.dims(), want.dims());
            for (a, e) in got.to_vec::<f32>()?.iter().zip(want.to_vec::<f32>()?) {
                assert!((a - e).abs() < 1e-5, "up2x mismatch ({b},{ci},{co},{h},{w}): {a} vs {e}");
            }
            if let Some(ref bv) = bi {
                grad_check(|xs| xs[0].conv2d_up2x(&xs[1], Some(&xs[2])), &[x, wt, bv.clone()])?;
            } else {
                grad_check(|xs| xs[0].conv2d_up2x(&xs[1], None), &[x, wt])?;
            }
        }

        // Zero-dim cases produce empty outputs and exact zero gradients for non-empty leaves.
        let x0 = Tensor::zeros([0, 3, 4, 4]).requires_grad_();
        let w0 = Tensor::randn([4, 3, 3, 3], 0.0, 0.3, &mut rng).requires_grad_();
        let b0 = Tensor::randn([4], 0.0, 0.3, &mut rng).requires_grad_();
        let y0 = x0.conv2d_up2x(&w0, Some(&b0))?;
        assert_eq!(y0.dims(), [0, 4, 8, 8]);
        let g0 = y0.backward_with(&Tensor::zeros([0, 4, 8, 8]))?;
        assert_eq!(g0.get(&w0).unwrap().to_vec::<f32>()?, vec![0.0; 4 * 3 * 9]);
        assert_eq!(g0.get(&b0).unwrap().to_vec::<f32>()?, vec![0.0; 4]);

        let xc = Tensor::zeros([2, 0, 3, 3]).requires_grad_();
        let wc = Tensor::zeros([4, 0, 3, 3]).requires_grad_();
        let bc = Tensor::randn([4], 0.0, 0.5, &mut rng).requires_grad_();
        let yc = xc.conv2d_up2x(&wc, Some(&bc))?;
        assert_eq!(yc.dims(), [2, 4, 6, 6]);
        let gc = yc.sum_all()?.backward()?;
        assert_eq!(gc.get(&bc).unwrap().to_vec::<f32>()?, vec![(2 * 6 * 6) as f32; 4]);

        // ModifiedInPlace check on saved coarse `x`.
        let xm = Tensor::randn([1, 2, 2, 2], 0.0, 0.5, &mut rng).requires_grad_();
        let wm = Tensor::randn([2, 2, 3, 3], 0.0, 0.5, &mut rng).requires_grad_();
        let ym = xm.conv2d_up2x(&wm, None)?;
        {
            let _ng = no_grad();
            xm.add_assign(&Tensor::ones([1, 2, 2, 2]))?;
        }
        assert!(matches!(ym.sum_all()?.backward(), Err(Error::ModifiedInPlace { .. })));

        // Validation: reject non-3x3 weights.
        let x_bad = Tensor::ones([1, 2, 2, 2]);
        let w_bad = Tensor::ones([2, 2, 1, 1]);
        assert!(x_bad.conv2d_up2x(&w_bad, None).is_err());
        Ok(())
    }

    #[test]
    fn conv2d_add_cpu_parity_grad_check_and_aliasing() -> Result<()> {
        let mut rng = Rng::seed(702);
        let p3 = CONV3X3_P1;
        let x = Tensor::randn([2, 4, 5, 5], 0.0, 0.6, &mut rng);
        let w = Tensor::randn([4, 4, 3, 3], 0.0, 0.4, &mut rng);
        let b = Tensor::randn([4], 0.0, 0.3, &mut rng);
        let res = Tensor::randn([2, 4, 5, 5], 0.0, 0.6, &mut rng);

        let got = x.conv2d_add(&w, Some(&b), &res, &p3)?;
        let want = x.conv2d_with(&w, Some(&b), &p3)?.add(&res)?;
        for (a, e) in got.to_vec::<f32>()?.iter().zip(want.to_vec::<f32>()?) {
            assert!((a - e).abs() < 1e-5, "conv2d_add mismatch: {a} vs {e}");
        }
        grad_check(
            |xs| xs[0].conv2d_add(&xs[1], Some(&xs[2]), &xs[3], &p3),
            &[x.clone(), w.clone(), b, res],
        )?;
        // Residual aliasing `x` itself (`res.same_storage(x)`).
        grad_check(|xs| xs[0].conv2d_add(&xs[1], None, &xs[0], &p3), &[x, w])?;
        Ok(())
    }
}
