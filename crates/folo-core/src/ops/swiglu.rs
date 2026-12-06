//! Fused SwiGLU activation (`silu(gate) * up`) and packed split variant (`[..., 2*H] -> [..., H]`).

use smallvec::SmallVec;

use super::{check_shape_eq, with_views_of};
use crate::{DType, Error, Result, Tensor};

fn opt_swiglu_unsupported<T>(f16: bool, r: Result<T>) -> Result<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(Error::NotSupported { .. }) => Ok(None),
        Err(Error::UnsupportedDType { .. } | Error::DTypeMismatch { .. }) if f16 => Ok(None),
        Err(e) => Err(e),
    }
}

fn to_f32_detached(t: &Tensor) -> Result<Tensor> {
    let d = t.detach();
    if d.dtype() == DType::F32 { Ok(d) } else { d.to_dtype(DType::F32) }
}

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
        let fused = opt_swiglu_unsupported(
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
        let (gate_inp, gate) = (self.clone(), self.detach());
        let (up_inp, up_d) = (up.clone(), up.detach());
        Ok(out.track_saved_cells(op, &[self, up], SmallVec::new(), move |g| {
            gate.check_same_device(g, op)?;
            let f32_seed_on_f16 = gate.dtype() == DType::F16 && g.dtype() == DType::F32;
            if !f32_seed_on_f16 {
                g.check_float_like(&gate, op)?;
            }
            let need_gate = gate_inp.requires_grad();
            let need_up = up_inp.requires_grad();
            if !need_gate && !need_up {
                return Ok(smallvec::smallvec![None, None]);
            }
            let res = if f32_seed_on_f16 {
                None
            } else {
                let b = gate.backend()?;
                opt_swiglu_unsupported(
                    gate.dtype() == DType::F16,
                    with_views_of([&gate, &up_d, g], |[gv, uv, dv]| {
                        b.swiglu_backward(gv, uv, dv, need_gate, need_up)
                    }),
                )?
            };
            let Some((dgs, dus)) = res else {
                return swiglu_backward_composite(&gate, &up_d, g, need_gate, need_up);
            };
            let dg = dgs.map(|s| Tensor::wrap(s, gate.shape().clone(), op)).transpose()?;
            let du = dus.map(|s| Tensor::wrap(s, up_d.shape().clone(), op)).transpose()?;
            Ok(smallvec::smallvec![dg, du])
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
        let out_shape = self.shape().with_dim(last, h);

        let b = self.backend()?;
        let fused =
            opt_swiglu_unsupported(self.dtype() == DType::F16, self.with_view(|v| b.swiglu_split(v)))?;
        let Some(ys) = fused else {
            return swiglu_split_composite(self, last, h);
        };
        let out = Tensor::wrap(ys, out_shape, op)?;
        if !Tensor::needs_track(&[self]) {
            return Ok(out);
        }
        let x = self.detach();
        Ok(out.track_saved_cells(op, &[self], SmallVec::new(), move |g| {
            x.check_same_device(g, op)?;
            let f32_seed_on_f16 = x.dtype() == DType::F16 && g.dtype() == DType::F32;
            if !f32_seed_on_f16 {
                g.check_float_like(&x, op)?;
            }
            let res = if f32_seed_on_f16 {
                None
            } else {
                let b = x.backend()?;
                opt_swiglu_unsupported(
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
        let g32 = gate.to_dtype(DType::F32)?;
        let u32 = up.to_dtype(DType::F32)?;
        return g32.silu()?.mul(&u32)?.to_dtype(DType::F16);
    }
    gate.silu()?.mul(up)
}

fn swiglu_split_composite(x: &Tensor, last: usize, h: usize) -> Result<Tensor> {
    if x.numel() == 0 {
        let out_shape = x.shape().with_dim(last, h);
        let out = Tensor::zeros_with(&out_shape, x.dtype(), x.device())?;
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
    let gate = x.narrow(last, 0, h)?;
    let up = x.narrow(last, h, h)?;
    gate.silu()?.mul(&up)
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
        let g32 = to_f32_detached(g)?;
        let gate32 = to_f32_detached(gate)?;
        let s = gate32.sigmoid()?;
        let dg = if need_gate {
            let up32 = to_f32_detached(up)?;
            let one_minus_s = s.rsub_scalar(1.0)?;
            let dsilu = s.add(&gate32.mul(&s)?.mul(&one_minus_s)?)?;
            let raw = g32.mul(&up32)?.mul(&dsilu)?;
            Some(if dt == DType::F32 { raw } else { raw.to_dtype(dt)? })
        } else {
            None
        };
        let du = if need_up {
            let raw = g32.mul(&gate32.mul(&s)?)?;
            Some(if dt == DType::F32 { raw } else { raw.to_dtype(dt)? })
        } else {
            None
        };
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
        let gate = x.narrow(last, 0, h)?;
        let up = x.narrow(last, h, h)?;
        let parts = swiglu_backward_composite(&gate, &up, g, true, true)?;
        let dx = Tensor::cat(&[parts[0].as_ref().unwrap(), parts[1].as_ref().unwrap()], last)?;
        Ok(smallvec::smallvec![Some(dx)])
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::backend::{Backend, BinaryOp, ReduceOp, UnaryOp, View, register_backend};
    use crate::cpu::CpuBackend;
    use crate::rng::Rng;
    use crate::testing::grad_check;
    use crate::{CpuStorage, Device, DeviceStorage, Layout, Storage};

    fn v1(t: &Tensor) -> Vec<f32> {
        t.to_vec::<f32>().unwrap()
    }

    #[test]
    fn swiglu_validation_empty_strided_and_grad_check() -> Result<()> {
        let mut rng = Rng::seed(301);
        let a = Tensor::randn([2, 3, 8], 0.0, 1.0, &mut rng);
        let b = Tensor::randn([2, 3, 7], 0.0, 1.0, &mut rng);
        assert!(a.swiglu(&b).is_err());
        assert!(Tensor::scalar(1.0).swiglu_split().is_err());
        assert!(b.swiglu_split().is_err());
        assert!(matches!(a.swiglu(&a.to_dtype(DType::F16)?), Err(Error::DTypeMismatch { .. })));

        // Empty tensors (B = 0 and H = 0).
        let (eg, eu) = (Tensor::zeros([0, 4]).requires_grad_(), Tensor::zeros([0, 4]).requires_grad_());
        let ey = eg.swiglu(&eu)?;
        let egr = ey.backward_with(&Tensor::zeros([0, 4]))?;
        assert_eq!(
            (ey.dims(), egr.get(&eg).unwrap().dims(), egr.get(&eu).unwrap().dims()),
            (&[0, 4][..], &[0, 4][..], &[0, 4][..])
        );

        let es = Tensor::zeros([0, 8]).requires_grad_();
        let esy = es.swiglu_split()?;
        let esgr = esy.backward_with(&Tensor::zeros([0, 4]))?;
        assert_eq!((esy.dims(), esgr.get(&es).unwrap().dims()), (&[0, 4][..], &[0, 8][..]));

        let eh = Tensor::zeros([2, 0]).requires_grad_();
        let ehy = eh.swiglu_split()?;
        let ehgr = ehy.backward_with(&Tensor::zeros([2, 0]))?;
        assert_eq!((ehy.dims(), ehgr.get(&eh).unwrap().dims()), (&[2, 0][..], &[2, 0][..]));

        // Finite-difference grad_check: contiguous, strided narrow views, non-contiguous transposed, and swiglu_split.
        let gate = Tensor::randn([2, 3, 5], 0.0, 1.0, &mut rng);
        let up = Tensor::randn([2, 3, 5], 0.0, 1.0, &mut rng);
        let coeff = Tensor::randn([2, 3, 5], 0.0, 1.0, &mut rng);
        grad_check(|xs| xs[0].swiglu(&xs[1])?.mul(&coeff)?.sum_all(), &[gate.clone(), up.clone()])?;

        let proj = Tensor::randn([2, 3, 10], 0.0, 1.0, &mut rng);
        grad_check(|xs| xs[0].swiglu_split()?.mul(&coeff)?.sum_all(), std::slice::from_ref(&proj))?;
        grad_check(
            |xs| {
                let g = xs[0].narrow(2, 0, 5)?;
                let u = xs[0].narrow(2, 5, 5)?;
                g.swiglu(&u)?.mul(&coeff)?.sum_all()
            },
            std::slice::from_ref(&proj),
        )?;

        // Non-contiguous transposed inputs.
        let gt = Tensor::randn([3, 2, 5], 0.0, 1.0, &mut rng);
        let ut = Tensor::randn([3, 2, 5], 0.0, 1.0, &mut rng);
        grad_check(
            |xs| xs[0].transpose(0, 1)?.swiglu(&xs[1].transpose(0, 1)?)?.mul(&coeff)?.sum_all(),
            &[gt, ut],
        )?;

        // Composite backward matches forward autograd directly.
        let g_ref = gate.detach().requires_grad_();
        let u_ref = up.detach().requires_grad_();
        let ref_grads = g_ref.silu()?.mul(&u_ref)?.backward_with(&coeff)?;
        let comp = swiglu_backward_composite(&gate, &up, &coeff, true, true)?;
        for (got, want) in [
            (comp[0].as_ref().unwrap(), ref_grads.get(&g_ref).unwrap()),
            (comp[1].as_ref().unwrap(), ref_grads.get(&u_ref).unwrap()),
        ] {
            assert!(v1(got).iter().zip(v1(want)).all(|(a, b)| (a - b).abs() < 1e-5));
        }

        let p_ref = proj.detach().requires_grad_();
        let p_grads = p_ref.swiglu_split()?.backward_with(&coeff)?;
        let p_comp = swiglu_split_backward_composite(&proj, &coeff, 2, 5)?;
        assert!(
            v1(p_comp[0].as_ref().unwrap())
                .iter()
                .zip(v1(p_grads.get(&p_ref).unwrap()))
                .all(|(a, b)| (a - b).abs() < 1e-5)
        );
        Ok(())
    }

    #[test]
    fn swiglu_f32_only_backend_falls_back_cleanly_for_f16() -> Result<()> {
        struct F32SwigluOnlyBackend(Device);
        impl F32SwigluOnlyBackend {
            fn unwrap(&self, s: &Storage) -> Storage {
                match s {
                    Storage::Device(d) => Storage::Cpu(d.downcast_ref::<CpuStorage>().unwrap().clone()),
                    Storage::Cpu(c) => Storage::Cpu(c.clone()),
                }
            }
            fn wrap(&self, s: Storage) -> Storage {
                let Storage::Cpu(c) = s else { unreachable!() };
                Storage::Device(DeviceStorage::new(self.0, c.dtype(), c.len(), c))
            }
        }
        impl Backend for F32SwigluOnlyBackend {
            fn name(&self) -> &'static str {
                "f32-swiglu-only"
            }
            fn computes_f16(&self) -> bool {
                true
            }
            fn full(&self, _: Device, dt: DType, len: usize, v: f64) -> Result<Storage> {
                Ok(self.wrap(CpuBackend.full(Device::Cpu, dt, len, v)?))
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
                let s = self.unwrap(src.storage);
                Ok(self.wrap(CpuBackend.cast(View::new(&s, src.layout), dtype)?))
            }
            fn unary(&self, op: UnaryOp, x: View<'_>) -> Result<Storage> {
                let s = self.unwrap(x.storage);
                Ok(self.wrap(CpuBackend.unary(op, View::new(&s, x.layout))?))
            }
            fn unary_backward(&self, op: UnaryOp, x: View<'_>, grad: View<'_>) -> Result<Storage> {
                let (xs, gs) = (self.unwrap(x.storage), self.unwrap(grad.storage));
                Ok(self.wrap(CpuBackend.unary_backward(
                    op,
                    View::new(&xs, x.layout),
                    View::new(&gs, grad.layout),
                )?))
            }
            fn binary(&self, op: BinaryOp, a: View<'_>, b: View<'_>) -> Result<Storage> {
                let (as_, bs) = (self.unwrap(a.storage), self.unwrap(b.storage));
                Ok(self.wrap(CpuBackend.binary(op, View::new(&as_, a.layout), View::new(&bs, b.layout))?))
            }
            fn reduce(&self, op: ReduceOp, x: View<'_>, dim: usize) -> Result<Storage> {
                let s = self.unwrap(x.storage);
                Ok(self.wrap(CpuBackend.reduce(op, View::new(&s, x.layout), dim)?))
            }
            fn swiglu(&self, gate: View<'_>, _up: View<'_>) -> Result<Storage> {
                if gate.storage.dtype() != DType::F32 {
                    return Err(Error::UnsupportedDType { op: "swiglu", dtype: gate.storage.dtype() });
                }
                Err(Error::NotSupported { op: "swiglu", backend: self.name() })
            }
            fn swiglu_split(&self, gate_up: View<'_>) -> Result<Storage> {
                if gate_up.storage.dtype() != DType::F32 {
                    return Err(Error::UnsupportedDType {
                        op: "swiglu_split",
                        dtype: gate_up.storage.dtype(),
                    });
                }
                Err(Error::NotSupported { op: "swiglu_split", backend: self.name() })
            }
        }

        let dev = Device::Gpu(48);
        register_backend(dev, Arc::new(F32SwigluOnlyBackend(dev)))?;
        let mut rng = Rng::seed(305);
        let p = Tensor::randn([2, 3, 12], 0.0, 1.0, &mut rng).to_dtype(DType::F16)?.to_dtype(DType::F32)?;
        let go = Tensor::randn([2, 3, 6], 0.0, 1.0, &mut rng).to_dtype(DType::F16)?.to_dtype(DType::F32)?;

        let lift = |t: &Tensor| -> Result<Tensor> {
            Ok(t.to_device(dev)?.to_dtype(DType::F16)?.detach().requires_grad_())
        };
        let p_d = lift(&p)?;
        let y_sp = p_d.swiglu_split()?;
        assert_eq!(y_sp.dtype(), DType::F16);
        let y_ref = p.swiglu_split()?;
        assert!(v1(&y_sp.to_dtype(DType::F32)?).iter().zip(v1(&y_ref)).all(|(a, b)| (a - b).abs() < 3e-3));
        let gr_sp = y_sp.backward_with(&go.to_device(dev)?.to_dtype(DType::F16)?)?;
        assert_eq!(gr_sp.get(&p_d).unwrap().dtype(), DType::F16);

        let g_d = lift(&p.narrow(2, 0, 6)?)?;
        let u_d = lift(&p.narrow(2, 6, 6)?)?;
        let y_sw = g_d.swiglu(&u_d)?;
        assert_eq!(y_sw.dtype(), DType::F16);
        assert!(v1(&y_sw.to_dtype(DType::F32)?).iter().zip(v1(&y_ref)).all(|(a, b)| (a - b).abs() < 3e-3));
        let gr_sw = y_sw.backward_with(&go.to_device(dev)?.to_dtype(DType::F16)?)?;
        assert_eq!(
            (gr_sw.get(&g_d).unwrap().dtype(), gr_sw.get(&u_d).unwrap().dtype()),
            (DType::F16, DType::F16)
        );
        Ok(())
    }
}
