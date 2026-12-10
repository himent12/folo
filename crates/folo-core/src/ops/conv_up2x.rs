//! Algebraically exact 4-quadrant `Upsample2x + Conv3x3` ([`Tensor::conv2d_up2x`]) and fused
//! residual-epilogue convolution ([`Tensor::conv2d_add`]), both with full autograd and AMP autocast.

use smallvec::SmallVec;

use super::{check_shape_eq, grads, opt_unsupported, push_unique_cell, with_views_of};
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
            let b_fb = if !casts(weight) && bias.is_some_and(casts) {
                bias.map(|b| b.to_dtype(DType::F16)).transpose()?
            } else {
                bias.cloned()
            };
            let y = x.conv2d_with(weight, b_fb.as_ref(), p)?;
            return y.add(&res);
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

    #[test]
    fn conv2d_act_cat_and_add_amp_fallback_regression() -> Result<()> {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::backend::{Backend, BinaryOp, ReduceOp, UnaryOp, View, register_backend};
        use crate::cpu::CpuBackend;
        use crate::storage::{CpuStorage, DeviceStorage};
        use crate::{Device, Layout, with_autocast};

        /// Mock F16-capable backend whose fused `conv2d_act_cat`/`conv2d_add` hooks return `NotSupported`,
        /// forcing the AMP fallback paths on CPU-only CI while counting `F32 -> F16` casts.
        struct FallbackF16Backend {
            dev: Device,
            casts_to_f16: Arc<AtomicUsize>,
        }
        impl FallbackF16Backend {
            fn unwrap(&self, s: &Storage) -> Storage {
                match s {
                    Storage::Device(d) => Storage::Cpu(d.downcast_ref::<CpuStorage>().unwrap().clone()),
                    Storage::Cpu(c) => Storage::Cpu(c.clone()),
                }
            }
            fn wrap(&self, s: Storage) -> Storage {
                let Storage::Cpu(c) = s else { unreachable!() };
                Storage::Device(DeviceStorage::new(self.dev, c.dtype(), c.len(), c))
            }
            fn to_f32(&self, v: View<'_>) -> Result<(Storage, Layout)> {
                let s = self.unwrap(v.storage);
                if s.dtype() == DType::F32 {
                    Ok((s, v.layout.clone()))
                } else {
                    let s32 = CpuBackend.cast(View::new(&s, v.layout), DType::F32)?;
                    Ok((s32, Layout::contiguous(v.shape().clone())))
                }
            }
            fn finish(&self, s: Storage, shape: &Shape, dt: DType) -> Result<Storage> {
                if s.dtype() == dt {
                    Ok(self.wrap(s))
                } else {
                    let out = CpuBackend.cast(View::new(&s, &Layout::contiguous(shape.clone())), dt)?;
                    Ok(self.wrap(out))
                }
            }
        }
        impl Backend for FallbackF16Backend {
            fn name(&self) -> &'static str {
                "fallback-f16-mock"
            }
            fn computes_f16(&self) -> bool {
                true
            }
            fn full(&self, _: Device, dt: DType, len: usize, v: f64) -> Result<Storage> {
                Ok(self.wrap(CpuBackend.full(Device::Cpu, dt, len, v)?))
            }
            fn alloc_uninit(&self, _: Device, dt: DType, len: usize) -> Result<Storage> {
                Ok(self.wrap(CpuBackend.alloc_uninit(Device::Cpu, dt, len)?))
            }
            fn upload(&self, _: Device, data: &CpuStorage) -> Result<Storage> {
                Ok(self.wrap(Storage::Cpu(data.clone())))
            }
            fn download(&self, src: View<'_>) -> Result<CpuStorage> {
                let s = self.unwrap(src.storage);
                CpuBackend.download(View::new(&s, src.layout))
            }
            fn copy_strided(&self, src: View<'_>) -> Result<Storage> {
                let s = self.unwrap(src.storage);
                Ok(self.wrap(CpuBackend.copy_strided(View::new(&s, src.layout))?))
            }
            fn copy_into(&self, dst: &mut Storage, dl: &Layout, src: View<'_>) -> Result<()> {
                let (mut d, s) = (self.unwrap(dst), self.unwrap(src.storage));
                CpuBackend.copy_into(&mut d, dl, View::new(&s, src.layout))?;
                *dst = self.wrap(d);
                Ok(())
            }
            fn cast(&self, src: View<'_>, dtype: DType) -> Result<Storage> {
                if src.storage.dtype() == DType::F32 && dtype == DType::F16 {
                    self.casts_to_f16.fetch_add(1, Ordering::Relaxed);
                }
                let s = self.unwrap(src.storage);
                Ok(self.wrap(CpuBackend.cast(View::new(&s, src.layout), dtype)?))
            }
            fn unary(&self, op: UnaryOp, x: View<'_>) -> Result<Storage> {
                let dt = x.storage.dtype();
                let (xs, xl) = self.to_f32(x)?;
                let y = CpuBackend.unary(op, View::new(&xs, &xl))?;
                self.finish(y, x.shape(), dt)
            }
            fn unary_backward(&self, op: UnaryOp, x: View<'_>, grad: View<'_>) -> Result<Storage> {
                let dt = grad.storage.dtype();
                let ((xs, xl), (gs, gl)) = (self.to_f32(x)?, self.to_f32(grad)?);
                let y = CpuBackend.unary_backward(op, View::new(&xs, &xl), View::new(&gs, &gl))?;
                self.finish(y, x.shape(), dt)
            }
            fn binary(&self, op: BinaryOp, a: View<'_>, b: View<'_>) -> Result<Storage> {
                let dt = a.storage.dtype();
                let ((as_, al), (bs, bl)) = (self.to_f32(a)?, self.to_f32(b)?);
                let y = CpuBackend.binary(op, View::new(&as_, &al), View::new(&bs, &bl))?;
                self.finish(y, a.shape(), dt)
            }
            fn reduce(&self, op: ReduceOp, x: View<'_>, dim: usize) -> Result<Storage> {
                let dt = x.storage.dtype();
                let (xs, xl) = self.to_f32(x)?;
                let y = CpuBackend.reduce(op, View::new(&xs, &xl), dim)?;
                self.finish(y, &x.shape().with_dim(dim, 1), dt)
            }
            fn conv2d(
                &self,
                x: View<'_>,
                w: View<'_>,
                bias: Option<View<'_>>,
                p: &Conv2dParams,
            ) -> Result<Storage> {
                let dt = x.storage.dtype();
                let ((xs, xl), (ws, wl)) = (self.to_f32(x)?, self.to_f32(w)?);
                let b32 = bias.map(|b| self.to_f32(b)).transpose()?;
                let y = CpuBackend.conv2d(
                    View::new(&xs, &xl),
                    View::new(&ws, &wl),
                    b32.as_ref().map(|(bs, bl)| View::new(bs, bl)),
                    p,
                )?;
                let [oh, ow] = p
                    .output_hw(
                        x.shape().dims()[2],
                        x.shape().dims()[3],
                        w.shape().dims()[2],
                        w.shape().dims()[3],
                    )
                    .unwrap();
                let out_shape = Shape::new(&[x.shape().dims()[0], w.shape().dims()[0], oh, ow]);
                self.finish(y, &out_shape, dt)
            }
            fn conv2d_backward_input(
                &self,
                grad: View<'_>,
                w: View<'_>,
                input_shape: &Shape,
                p: &Conv2dParams,
            ) -> Result<Storage> {
                let dt = grad.storage.dtype();
                let ((gs, gl), (ws, wl)) = (self.to_f32(grad)?, self.to_f32(w)?);
                let y = CpuBackend.conv2d_backward_input(
                    View::new(&gs, &gl),
                    View::new(&ws, &wl),
                    input_shape,
                    p,
                )?;
                self.finish(y, input_shape, dt)
            }
            fn conv2d_backward_weight(
                &self,
                x: View<'_>,
                grad: View<'_>,
                weight_shape: &Shape,
                p: &Conv2dParams,
            ) -> Result<Storage> {
                let dt = x.storage.dtype();
                let ((xs, xl), (gs, gl)) = (self.to_f32(x)?, self.to_f32(grad)?);
                let y = CpuBackend.conv2d_backward_weight(
                    View::new(&xs, &xl),
                    View::new(&gs, &gl),
                    weight_shape,
                    p,
                )?;
                self.finish(y, weight_shape, dt)
            }
        }

        let dev = Device::Gpu(50);
        let casts_to_f16 = Arc::new(AtomicUsize::new(0));
        register_backend(dev, Arc::new(FallbackF16Backend { dev, casts_to_f16: casts_to_f16.clone() }))?;
        let mut rng = Rng::seed(703);

        let assert_near = |got: &Tensor, want: &Tensor, tol: f32, msg: &str| {
            let g =
                got.to_device(Device::Cpu).unwrap().to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
            let w =
                want.to_device(Device::Cpu).unwrap().to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
            assert_eq!(g.len(), w.len(), "{msg}: len mismatch");
            for (i, (&a, &e)) in g.iter().zip(&w).enumerate() {
                assert!((a - e).abs() <= tol, "{msg}[{i}]: {a} vs {e}");
            }
        };

        // 1. conv2d_act_cat AMP training fallback: mixed F16/F32 with 5 branches (xs.len() > 4).
        let xs_cpu: Vec<Tensor> = (0..5).map(|_| Tensor::randn([1, 2, 4, 4], 0.0, 0.4, &mut rng)).collect();
        let w_cpu = Tensor::randn([4, 10, 3, 3], 0.0, 0.25, &mut rng);
        let b_cpu = Tensor::randn([4], 0.0, 0.2, &mut rng);
        let go_cpu = Tensor::randn([1, 4, 4, 4], 0.0, 0.3, &mut rng);
        let xs_ref: Vec<Tensor> = xs_cpu.iter().map(|t| t.detach().requires_grad_()).collect();
        let xs_ref_p: Vec<&Tensor> = xs_ref.iter().collect();
        let (w_ref, b_ref) = (w_cpu.detach().requires_grad_(), b_cpu.detach().requires_grad_());
        let y_ref = Tensor::cat(&xs_ref_p, 1)?.conv2d_with(&w_ref, Some(&b_ref), &CONV3X3_P1)?.sigmoid()?;
        let g_ref = y_ref.backward_with(&go_cpu)?;

        let xs_mix: Vec<Tensor> = xs_cpu
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let d = t.to_device(dev)?;
                let d = if i % 2 == 0 { d.to_dtype(DType::F16)? } else { d };
                Ok(d.detach().requires_grad_())
            })
            .collect::<Result<_>>()?;
        let xs_mix_p: Vec<&Tensor> = xs_mix.iter().collect();
        let w_d = w_cpu.to_device(dev)?.detach().requires_grad_();
        let b_d = b_cpu.to_device(dev)?.detach().requires_grad_();
        let y_mix = with_autocast(true, || {
            Tensor::conv2d_act_cat(&xs_mix_p, &w_d, Some(&b_d), &CONV3X3_P1, Some(UnaryOp::Sigmoid))
        })?;
        assert_eq!(y_mix.dtype(), DType::F16);
        assert_near(&y_mix, &y_ref, 2e-2, "cat AMP mixed 5-branch fwd");
        let go_f16 = go_cpu.to_device(dev)?.to_dtype(DType::F16)?;
        let g_mix = y_mix.backward_with(&go_f16)?;
        for (i, (xd, xr)) in xs_mix.iter().zip(&xs_ref).enumerate() {
            let gd = g_mix.get(xd).unwrap();
            assert_eq!(gd.dtype(), xd.dtype(), "cat AMP mixed dx[{i}] dtype");
            assert_near(gd, g_ref.get(xr).unwrap(), 3e-2, &format!("cat AMP mixed dx[{i}]"));
        }
        assert_eq!(g_mix.get(&w_d).unwrap().dtype(), DType::F32);
        assert_eq!(g_mix.get(&b_d).unwrap().dtype(), DType::F32);
        assert_near(g_mix.get(&w_d).unwrap(), g_ref.get(&w_ref).unwrap(), 3e-2, "cat AMP mixed dw");
        assert_near(g_mix.get(&b_d).unwrap(), g_ref.get(&b_ref).unwrap(), 3e-2, "cat AMP mixed db");

        // 2. conv2d_act_cat AMP training fallback: all-F32 5-branch does not double-cast inputs.
        let xs_f32: Vec<Tensor> =
            xs_cpu.iter().map(|t| Ok(t.to_device(dev)?.detach().requires_grad_())).collect::<Result<_>>()?;
        let xs_f32_p: Vec<&Tensor> = xs_f32.iter().collect();
        let w_d2 = w_cpu.to_device(dev)?.detach().requires_grad_();
        let b_d2 = b_cpu.to_device(dev)?.detach().requires_grad_();
        casts_to_f16.store(0, Ordering::Relaxed);
        let y_f32 = with_autocast(true, || {
            Tensor::conv2d_act_cat(&xs_f32_p, &w_d2, Some(&b_d2), &CONV3X3_P1, Some(UnaryOp::Sigmoid))
        })?;
        assert_eq!(y_f32.dtype(), DType::F16);
        assert_eq!(
            casts_to_f16.load(Ordering::Relaxed),
            7,
            "expected 5 input casts + 1 weight + 1 bias (no double-cast)"
        );

        // 3. conv2d_act_cat AMP training fallback: non-contiguous branch + F16 weight + F32 bias.
        let a_c = Tensor::randn([1, 2, 4, 4], 0.0, 0.4, &mut rng);
        let b_c = Tensor::randn([1, 2, 4, 4], 0.0, 0.4, &mut rng);
        let w2_c = Tensor::randn([3, 4, 3, 3], 0.0, 0.25, &mut rng);
        let bi2_c = Tensor::randn([3], 0.0, 0.2, &mut rng);
        let go2_c = Tensor::randn([1, 3, 4, 4], 0.0, 0.3, &mut rng);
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

        let a_d = a_c.to_device(dev)?.to_dtype(DType::F16)?.detach().requires_grad_();
        let b_d_t = b_c.to_device(dev)?.detach().requires_grad_();
        let b_nc = b_d_t.transpose(2, 3)?;
        let w2_d = w2_c.to_device(dev)?.to_dtype(DType::F16)?.detach().requires_grad_();
        let bi2_d = bi2_c.to_device(dev)?.detach().requires_grad_();
        let y2_d = with_autocast(true, || {
            Tensor::conv2d_act_cat(&[&a_d, &b_nc], &w2_d, Some(&bi2_d), &CONV3X3_P1, Some(UnaryOp::Tanh))
        })?;
        assert_eq!(y2_d.dtype(), DType::F16);
        assert_near(&y2_d, &y2_ref, 2e-2, "cat AMP non-contig F16-w/F32-b fwd");
        let g2_d = y2_d.backward_with(&go2_c.to_device(dev)?.to_dtype(DType::F16)?)?;
        assert_eq!(g2_d.get(&a_d).unwrap().dtype(), DType::F16);
        assert_eq!(g2_d.get(&b_d_t).unwrap().dtype(), DType::F32);
        assert_eq!(g2_d.get(&w2_d).unwrap().dtype(), DType::F16);
        assert_eq!(g2_d.get(&bi2_d).unwrap().dtype(), DType::F32);
        assert_near(g2_d.get(&bi2_d).unwrap(), g2_ref.get(&bi2r).unwrap(), 3e-2, "cat AMP F16-w/F32-b db");

        // 4. conv2d_add AMP fallback: depthwise (groups > 1) with F16 x/weight/res and F32 bias.
        let p_dw = Conv2dParams { stride: [1, 1], padding: [1, 1], dilation: [1, 1], groups: 4 };
        let xd_c = Tensor::randn([2, 4, 4, 4], 0.0, 0.5, &mut rng);
        let wd_c = Tensor::randn([4, 1, 3, 3], 0.0, 0.3, &mut rng);
        let bd_c = Tensor::randn([4], 0.0, 0.25, &mut rng);
        let rd_c = Tensor::randn([2, 4, 4, 4], 0.0, 0.5, &mut rng);
        let god_c = Tensor::randn([2, 4, 4, 4], 0.0, 0.3, &mut rng);
        let (xdr, wdr, bdr, rdr) = (
            xd_c.detach().requires_grad_(),
            wd_c.detach().requires_grad_(),
            bd_c.detach().requires_grad_(),
            rd_c.detach().requires_grad_(),
        );
        let yd_ref = xdr.conv2d_with(&wdr, Some(&bdr), &p_dw)?.add(&rdr)?;
        let gd_ref = yd_ref.backward_with(&god_c)?;

        let x_f16 = xd_c.to_device(dev)?.to_dtype(DType::F16)?.detach().requires_grad_();
        let w_f16 = wd_c.to_device(dev)?.to_dtype(DType::F16)?.detach().requires_grad_();
        let b_f32 = bd_c.to_device(dev)?.detach().requires_grad_();
        let r_f16 = rd_c.to_device(dev)?.to_dtype(DType::F16)?.detach().requires_grad_();
        let y_dw = with_autocast(true, || x_f16.conv2d_add(&w_f16, Some(&b_f32), &r_f16, &p_dw))?;
        assert_eq!(y_dw.dtype(), DType::F16);
        assert_near(&y_dw, &yd_ref, 2e-2, "conv2d_add AMP depthwise F16-xw/F32-b fwd");
        let g_dw = y_dw.backward_with(&god_c.to_device(dev)?.to_dtype(DType::F16)?)?;
        assert_eq!(g_dw.get(&x_f16).unwrap().dtype(), DType::F16);
        assert_eq!(g_dw.get(&w_f16).unwrap().dtype(), DType::F16);
        assert_eq!(g_dw.get(&b_f32).unwrap().dtype(), DType::F32);
        assert_eq!(g_dw.get(&r_f16).unwrap().dtype(), DType::F16);
        assert_near(g_dw.get(&x_f16).unwrap(), gd_ref.get(&xdr).unwrap(), 3e-2, "conv2d_add AMP dw dx");
        assert_near(g_dw.get(&w_f16).unwrap(), gd_ref.get(&wdr).unwrap(), 3e-2, "conv2d_add AMP dw dw");
        assert_near(g_dw.get(&b_f32).unwrap(), gd_ref.get(&bdr).unwrap(), 3e-2, "conv2d_add AMP dw db");
        assert_near(g_dw.get(&r_f16).unwrap(), gd_ref.get(&rdr).unwrap(), 3e-2, "conv2d_add AMP dw dres");

        // 5. conv2d_add AMP fallback: all-F32 depthwise does not double-cast x or residual.
        let x_f32 = xd_c.to_device(dev)?.detach().requires_grad_();
        let w_f32 = wd_c.to_device(dev)?.detach().requires_grad_();
        let b_f32_2 = bd_c.to_device(dev)?.detach().requires_grad_();
        let r_f32 = rd_c.to_device(dev)?.detach().requires_grad_();
        casts_to_f16.store(0, Ordering::Relaxed);
        let y_dw_f32 = with_autocast(true, || x_f32.conv2d_add(&w_f32, Some(&b_f32_2), &r_f32, &p_dw))?;
        assert_eq!(y_dw_f32.dtype(), DType::F16);
        assert_eq!(
            casts_to_f16.load(Ordering::Relaxed),
            4,
            "expected 1 cast each for x, res, weight, bias (no double-cast)"
        );
        Ok(())
    }
}
