//! Fused SwiGLU activation (`silu(gate) * up`) and packed split variant (`[..., 2*H] -> [..., H]`).

use smallvec::SmallVec;

use super::{
    cast_dtype, check_bwd_grad_f16, check_shape_eq, opt_unsupported_f16, to_f32_detached, with_views_of,
};
use crate::cpu::swiglu_split as cpu;
use crate::{DType, Error, Result, Tensor};

impl Tensor {
    /// Fused SwiGLU `silu(self) * up` (`self` is `gate`, matching shapes and dtypes).
    ///
    /// Backward recomputes `sigmoid(gate)` so no intermediate `silu(gate)` buffer is retained.
    pub fn swiglu(&self, up: &Tensor) -> Result<Tensor> {
        let op = "swiglu";
        self.check_same_device(up, op)?;
        self.check_float(op)?;
        up.check_float_like(self, op)?;
        check_shape_eq(op, self.shape(), up.shape())?;

        let b = self.backend()?;
        let fused = opt_unsupported_f16(
            self.dtype() == DType::F16,
            with_views_of([self, up], |[gv, uv]| b.swiglu(gv, uv)),
        )?;
        let Some(ys) = fused else {
            return swiglu_composite(self, up);
        };
        let out = Tensor::wrap(ys, self.shape().clone(), op)?;
        if !Tensor::needs_track(&[self, up]) {
            return Ok(out);
        }
        let (gate_inp, gate, up_inp, up_d) = (self.clone(), self.detach(), up.clone(), up.detach());
        Ok(out.track_saved_cells(op, &[self, up], SmallVec::new(), move |g| {
            let f32_on_f16 = check_bwd_grad_f16(&gate, g, op)?;
            let (need_gate, need_up) = (gate_inp.requires_grad(), up_inp.requires_grad());
            if !need_gate && !need_up {
                return Ok(smallvec::smallvec![None, None]);
            }
            let res = if f32_on_f16 {
                None
            } else {
                let b = gate.backend()?;
                opt_unsupported_f16(
                    gate.dtype() == DType::F16,
                    with_views_of([&gate, &up_d, g], |[gv, uv, dv]| {
                        b.swiglu_backward(gv, uv, dv, need_gate, need_up)
                    }),
                )?
            };
            let Some((dgs, dus)) = res else {
                return swiglu_backward_composite(&gate, &up_d, g, need_gate, need_up);
            };
            Ok(smallvec::smallvec![
                dgs.map(|s| Tensor::wrap(s, gate.shape().clone(), op)).transpose()?,
                dus.map(|s| Tensor::wrap(s, up_d.shape().clone(), op)).transpose()?,
            ])
        }))
    }

    /// Fused SwiGLU over packed `[..., 2*H]`, splitting the last dimension into `(gate, up)` and
    /// returning `silu(gate) * up` of shape `[..., H]`.
    ///
    /// Backward writes the packed gradient `[..., 2*H]` directly in a single kernel pass without
    /// intermediate `narrow` scatter/add overhead or saved `silu(gate)` activations.
    pub fn swiglu_split(&self) -> Result<Tensor> {
        let op = "swiglu_split";
        self.check_float(op)?;
        if self.rank() == 0 {
            return Err(Error::invalid_shape(op, self.shape(), "needs rank >= 1"));
        }
        let last = self.rank() - 1;
        let d2 = self.dims()[last];
        if !d2.is_multiple_of(2) {
            return Err(Error::invalid_shape(
                op,
                self.shape(),
                format!("last dimension must be even (got {d2})"),
            ));
        }
        let h = d2 / 2;
        // The CPU kernels take tensors, since they must not run in parallel under the lock of `with_view`.
        let native = self.device().is_cpu() && self.dtype() == DType::F32;
        let out = if native {
            cpu::forward(self)?
        } else {
            let b = self.backend()?;
            let fused =
                opt_unsupported_f16(self.dtype() == DType::F16, self.with_view(|v| b.swiglu_split(v)))?;
            let Some(ys) = fused else {
                return swiglu_split_composite(self, last, h);
            };
            Tensor::wrap(ys, self.shape().with_dim(last, h), op)?
        };
        if !Tensor::needs_track(&[self]) {
            return Ok(out);
        }
        let x = self.detach();
        Ok(out.track_saved_cells(op, &[self], SmallVec::new(), move |g| {
            let f32_on_f16 = check_bwd_grad_f16(&x, g, op)?;
            if native {
                return Ok(smallvec::smallvec![Some(cpu::backward(&x, g)?)]);
            }
            let res = if f32_on_f16 {
                None
            } else {
                let b = x.backend()?;
                opt_unsupported_f16(
                    x.dtype() == DType::F16,
                    with_views_of([&x, g], |[xv, gv]| b.swiglu_split_backward(xv, gv)),
                )?
            };
            let Some(dxs) = res else {
                return swiglu_split_backward_composite(&x, g, last, h);
            };
            Ok(smallvec::smallvec![Some(Tensor::wrap(dxs, x.shape().clone(), op)?)])
        }))
    }
}

fn swiglu_composite(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    if gate.dtype() == DType::F16 {
        return gate.to_dtype(DType::F32)?.silu()?.mul(&up.to_dtype(DType::F32)?)?.to_dtype(DType::F16);
    }
    gate.silu()?.mul(up)
}

fn swiglu_split_composite(x: &Tensor, last: usize, h: usize) -> Result<Tensor> {
    if x.numel() == 0 {
        let out = Tensor::zeros_with(x.shape().with_dim(last, h), x.dtype(), x.device())?;
        if !Tensor::needs_track(&[x]) {
            return Ok(out);
        }
        let xd = x.detach();
        return Ok(out.track_saved_cells("swiglu_split", &[x], SmallVec::new(), move |_| {
            Ok(smallvec::smallvec![Some(xd.zeros_like()?)])
        }));
    }
    if x.dtype() == DType::F16 {
        return swiglu_split_composite(&x.to_dtype(DType::F32)?, last, h)?.to_dtype(DType::F16);
    }
    x.narrow(last, 0, h)?.silu()?.mul(&x.narrow(last, h, h)?)
}

fn swiglu_backward_composite(
    gate: &Tensor,
    up: &Tensor,
    g: &Tensor,
    need_gate: bool,
    need_up: bool,
) -> Result<SmallVec<[Option<Tensor>; 2]>> {
    let dt = gate.dtype();
    if gate.numel() == 0 {
        return Ok(smallvec::smallvec![
            need_gate.then(|| gate.zeros_like()).transpose()?,
            need_up.then(|| up.zeros_like()).transpose()?,
        ]);
    }
    crate::with_no_grad(|| {
        let (g32, gate32) = (to_f32_detached(g)?, to_f32_detached(gate)?);
        let s = gate32.sigmoid()?;
        let dg = need_gate
            .then(|| {
                let dsilu = s.add(&gate32.mul(&s)?.mul(&s.rsub_scalar(1.0)?)?)?;
                cast_dtype(g32.mul(&to_f32_detached(up)?)?.mul(&dsilu)?, dt)
            })
            .transpose()?;
        let du = need_up.then(|| cast_dtype(g32.mul(&gate32.mul(&s)?)?, dt)).transpose()?;
        Ok(smallvec::smallvec![dg, du])
    })
}

fn swiglu_split_backward_composite(
    x: &Tensor,
    g: &Tensor,
    last: usize,
    h: usize,
) -> Result<SmallVec<[Option<Tensor>; 2]>> {
    if x.numel() == 0 {
        return Ok(smallvec::smallvec![Some(x.zeros_like()?)]);
    }
    crate::with_no_grad(|| {
        let parts = swiglu_backward_composite(&x.narrow(last, 0, h)?, &x.narrow(last, h, h)?, g, true, true)?;
        Ok(smallvec::smallvec![Some(Tensor::cat(
            &[parts[0].as_ref().unwrap(), parts[1].as_ref().unwrap()],
            last
        )?)])
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Device;
    use crate::ops::test_mock::{MockF16Backend, assert_close};
    use crate::rng::Rng;
    use crate::testing::grad_check;

    #[test]
    fn swiglu_validation_empty_strided_and_grad_check() -> Result<()> {
        let mut rng = Rng::seed(301);
        let (a, b) =
            (Tensor::randn([2, 3, 8], 0.0, 1.0, &mut rng), Tensor::randn([2, 3, 7], 0.0, 1.0, &mut rng));
        assert!(
            a.swiglu(&b).is_err() && Tensor::scalar(1.0).swiglu_split().is_err() && b.swiglu_split().is_err()
        );
        assert!(matches!(a.swiglu(&a.to_dtype(DType::F16)?), Err(Error::DTypeMismatch { .. })));

        // Empty tensors (B = 0 and H = 0).
        let (eg, eu) = (Tensor::zeros([0, 4]).requires_grad_(), Tensor::zeros([0, 4]).requires_grad_());
        let ey = eg.swiglu(&eu)?;
        let egr = ey.backward_with(&Tensor::zeros([0, 4]))?;
        assert_eq!(
            (ey.dims(), egr.get(&eg).unwrap().dims(), egr.get(&eu).unwrap().dims()),
            (&[0, 4][..], &[0, 4][..], &[0, 4][..])
        );
        for (in_s, out_s) in [([0, 8], [0, 4]), ([2, 0], [2, 0])] {
            let es = Tensor::zeros(in_s).requires_grad_();
            let esy = es.swiglu_split()?;
            let esgr = esy.backward_with(&Tensor::zeros(out_s))?;
            assert_eq!((esy.dims(), esgr.get(&es).unwrap().dims()), (&out_s[..], &in_s[..]));
        }

        // Finite-difference grad_check: contiguous, strided narrow, transposed, and swiglu_split.
        let (gate, up, coeff, proj) = (
            Tensor::randn([2, 3, 5], 0.0, 1.0, &mut rng),
            Tensor::randn([2, 3, 5], 0.0, 1.0, &mut rng),
            Tensor::randn([2, 3, 5], 0.0, 1.0, &mut rng),
            Tensor::randn([2, 3, 10], 0.0, 1.0, &mut rng),
        );
        grad_check(|xs| xs[0].swiglu(&xs[1])?.mul(&coeff)?.sum_all(), &[gate.clone(), up.clone()])?;
        grad_check(|xs| xs[0].swiglu_split()?.mul(&coeff)?.sum_all(), std::slice::from_ref(&proj))?;
        grad_check(
            |xs| xs[0].narrow(2, 0, 5)?.swiglu(&xs[0].narrow(2, 5, 5)?)?.mul(&coeff)?.sum_all(),
            std::slice::from_ref(&proj),
        )?;
        let (gt, ut) =
            (Tensor::randn([3, 2, 5], 0.0, 1.0, &mut rng), Tensor::randn([3, 2, 5], 0.0, 1.0, &mut rng));
        grad_check(
            |xs| xs[0].transpose(0, 1)?.swiglu(&xs[1].transpose(0, 1)?)?.mul(&coeff)?.sum_all(),
            &[gt, ut],
        )?;

        // Composite backward matches forward autograd directly.
        let (g_ref, u_ref) = (gate.detach().requires_grad_(), up.detach().requires_grad_());
        let ref_grads = g_ref.silu()?.mul(&u_ref)?.backward_with(&coeff)?;
        let comp = swiglu_backward_composite(&gate, &up, &coeff, true, true)?;
        assert_close(comp[0].as_ref().unwrap(), ref_grads.get(&g_ref).unwrap(), 1e-5, "swiglu_dg");
        assert_close(comp[1].as_ref().unwrap(), ref_grads.get(&u_ref).unwrap(), 1e-5, "swiglu_du");

        let p_ref = proj.detach().requires_grad_();
        let p_grads = p_ref.swiglu_split()?.backward_with(&coeff)?;
        let p_comp = swiglu_split_backward_composite(&proj, &coeff, 2, 5)?;
        assert_close(p_comp[0].as_ref().unwrap(), p_grads.get(&p_ref).unwrap(), 1e-5, "swiglu_split_dx");
        Ok(())
    }

    #[test]
    fn swiglu_f32_only_backend_falls_back_cleanly_for_f16() -> Result<()> {
        let dev = Device::Gpu(48);
        MockF16Backend::register(dev)?;
        let mut rng = Rng::seed(305);
        let p = Tensor::randn([2, 3, 12], 0.0, 1.0, &mut rng).to_dtype(DType::F16)?.to_dtype(DType::F32)?;
        let go = Tensor::randn([2, 3, 6], 0.0, 1.0, &mut rng).to_dtype(DType::F16)?.to_dtype(DType::F32)?;
        let lift = |t: &Tensor| -> Result<Tensor> {
            Ok(t.to_device(dev)?.to_dtype(DType::F16)?.detach().requires_grad_())
        };

        let (p_d, go_d, y_ref) = (lift(&p)?, go.to_device(dev)?.to_dtype(DType::F16)?, p.swiglu_split()?);
        let y_sp = p_d.swiglu_split()?;
        assert_eq!(y_sp.dtype(), DType::F16);
        assert_close(&y_sp, &y_ref, 3e-3, "swiglu_split_f16");
        assert_eq!(y_sp.backward_with(&go_d)?.get(&p_d).unwrap().dtype(), DType::F16);

        let (g_d, u_d) = (lift(&p.narrow(2, 0, 6)?)?, lift(&p.narrow(2, 6, 6)?)?);
        let y_sw = g_d.swiglu(&u_d)?;
        assert_eq!(y_sw.dtype(), DType::F16);
        assert_close(&y_sw, &y_ref, 3e-3, "swiglu_f16");
        let gr_sw = y_sw.backward_with(&go_d)?;
        assert_eq!(
            (gr_sw.get(&g_d).unwrap().dtype(), gr_sw.get(&u_d).unwrap().dtype()),
            (DType::F16, DType::F16)
        );
        Ok(())
    }
}
