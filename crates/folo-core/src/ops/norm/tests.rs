use super::adaln::layer_norm_adaln_backward_composite;
use super::group_film::group_norm_film_act_backward_composite;
use crate::backend::{Backend, NormAct, View};
use crate::cpu::CpuBackend;
use crate::rng::Rng;
use crate::testing::grad_check;
use crate::{CpuStorage, DType, Error, Layout, Result, Storage, Tensor};

fn v1(t: &Tensor) -> Vec<f32> {
    t.to_vec::<f32>().unwrap()
}

#[test]
fn norm_validation_aliasing_composite_and_edge_cases() -> Result<()> {
    let (s, x, bad_w, z) = (
        Tensor::scalar(1.0),
        Tensor::randn([2, 6], 0.0, 1.0, &mut Rng::seed(101)),
        Tensor::ones([5]),
        Tensor::zeros([2, 0]),
    );
    assert!(s.layer_norm(None, None, 1e-5).is_err() && s.rms_norm(None, 1e-5).is_err());
    assert!(
        x.layer_norm(None, None, -1e-5).is_err()
            && x.layer_norm(None, None, f32::NAN).is_err()
            && x.rms_norm(None, f32::INFINITY).is_err()
    );
    assert!(
        x.layer_norm(Some(&bad_w), None, 1e-5).is_err()
            && x.layer_norm(None, Some(&bad_w), 1e-5).is_err()
            && x.rms_norm(Some(&bad_w), 1e-5).is_err()
    );
    assert!(z.layer_norm(None, None, 1e-5).is_err() && z.rms_norm(None, 1e-5).is_err());

    let (empty, w, b) = (
        Tensor::zeros([0, 6]).requires_grad_(),
        Tensor::ones([6]).requires_grad_(),
        Tensor::zeros([6]).requires_grad_(),
    );
    let y = empty.layer_norm(Some(&w), Some(&b), 1e-5)?;
    let g = y.backward_with(&Tensor::zeros([0, 6]))?;
    assert_eq!(
        (y.dims(), v1(g.get(&w).unwrap()), v1(g.get(&b).unwrap())),
        (&[0, 6][..], vec![0.0; 6], vec![0.0; 6])
    );

    let v = Tensor::from_slice(&[1.0f32, 2., 3., 4.], [4])?.requires_grad_();
    assert_eq!(v.layer_norm(Some(&v), Some(&v), 1e-5)?.sum_all()?.backward()?.get(&v).unwrap().dims(), &[4]);
    assert_eq!(v.rms_norm(Some(&v), 1e-5)?.sum_all()?.backward()?.get(&v).unwrap().dims(), &[4]);

    let mut rng = Rng::seed(102);
    let x = Tensor::randn([4, 3, 19], 0.2, 1.5, &mut rng);
    let (w, b, eps) =
        (Tensor::randn([19], 1.0, 0.3, &mut rng), Tensor::randn([19], 0.0, 0.2, &mut rng), 1e-5);
    let diff = x.sub(&x.mean(-1, true)?)?;
    let ref_ln = diff.mul(&diff.square()?.mean(-1, true)?.add_scalar(eps)?.rsqrt()?)?.mul(&w)?.add(&b)?;
    let ref_rms = x.mul(&x.square()?.mean(-1, true)?.add_scalar(eps)?.rsqrt()?)?.mul(&w)?;
    assert!(
        v1(&x.layer_norm(Some(&w), Some(&b), eps)?)
            .iter()
            .zip(v1(&ref_ln))
            .all(|(a, b)| (a - b).abs() < 1e-5)
    );
    assert!(v1(&x.rms_norm(Some(&w), eps)?).iter().zip(v1(&ref_rms)).all(|(a, b)| (a - b).abs() < 1e-5));

    let x8 = Storage::Cpu(CpuStorage::F32(vec![1.0; 8]));
    let (w1, s1) = (Storage::Cpu(CpuStorage::F32(vec![1.0])), Storage::Cpu(CpuStorage::F32(vec![1.0])));
    let (lx8, lw1, ls1) = (Layout::contiguous([8]), Layout::contiguous([1]), Layout::contiguous([1]));
    let (vx, vw, vs) = (View::new(&x8, &lx8), View::new(&w1, &lw1), View::new(&s1, &ls1));
    assert!(
        CpuBackend.rms_norm(vx, Some(vw), 1e-5).is_err()
            && CpuBackend.layer_norm(vx, Some(vw), None, 1e-5).is_err()
    );
    assert!(CpuBackend.rms_norm_backward(vx, vw, None, vs, false).is_err());

    // Post-forward `set_requires_grad(true)` does not retroactively differentiate already-recorded norms,
    // while newly recorded ops observe it and `set_requires_grad(false)` suppresses live leaf gradients.
    let (x, w, b) = (
        Tensor::randn([3, 8], 0.0, 1.0, &mut Rng::seed(103)).requires_grad_(),
        Tensor::ones([8]),
        Tensor::zeros([8]),
    );
    let (y_ln, y_rms) = (x.layer_norm(Some(&w), Some(&b), 1e-5)?, x.rms_norm(Some(&w), 1e-5)?);
    w.set_requires_grad(true);
    b.set_requires_grad(true);
    let g_ln = y_ln.sum_all()?.backward()?;
    assert!(
        g_ln.get(&w).is_none() && g_ln.get(&b).is_none() && y_rms.sum_all()?.backward()?.get(&w).is_none()
    );
    let (y_ln2, y_rms2) = (x.layer_norm(Some(&w), Some(&b), 1e-5)?, x.rms_norm(Some(&w), 1e-5)?);
    let g_ln2 = y_ln2.sum_all()?.backward()?;
    assert!(
        g_ln2.get(&w).is_some() && g_ln2.get(&b).is_some() && y_rms2.sum_all()?.backward()?.get(&w).is_some()
    );
    w.set_requires_grad(false);
    let g_ln3 = y_ln2.sum_all()?.backward()?;
    assert!(
        g_ln3.get(&w).is_none() && g_ln3.get(&b).is_some() && y_rms2.sum_all()?.backward()?.get(&w).is_none()
    );

    let big = Tensor::from_slice(&[100_000_000.0f32, 100_000_008.0], [2])?.requires_grad_();
    assert_eq!(v1(big.var(0, false, false)?.backward()?.get(&big).unwrap()), [-4.0, 4.0]);
    let dx = v1(big.layer_norm(None, None, 0.0)?.sum_all()?.backward()?.get(&big).unwrap());
    assert!((dx[0] + dx[1]).abs() < 1e-6 && (dx[0] - 0.088_388_35).abs() < 1e-5, "{dx:?}");
    for val in [1e20f32, 1e-23] {
        let t1 = Tensor::from_slice(&[val], [1])?;
        assert!((t1.rms_norm(None, 0.0)?.item::<f32>()? - 1.0).abs() < 1e-6);
        assert!((super::scaled_normalize(&t1, 0.0)?.item::<f32>()? - 1.0).abs() < 1e-6);
        let t2 = v1(&Tensor::from_slice(&[val, -val], [2])?.layer_norm(None, None, 0.0)?);
        assert!((t2[0] - 1.0).abs() < 1e-6 && (t2[1] + 1.0).abs() < 1e-6);
    }

    let (xf32, wf32) = (Tensor::ones([2, 4]), Tensor::ones([4]));
    let (xf16, wf16, bf16) =
        (xf32.to_dtype(DType::F16)?, wf32.to_dtype(DType::F16)?, Tensor::zeros([4]).to_dtype(DType::F16)?);
    for r in [
        xf32.layer_norm(Some(&wf16), None, 1e-5),
        xf32.layer_norm(None, Some(&bf16), 1e-5),
        xf32.rms_norm(Some(&wf16), 1e-5),
        xf16.layer_norm(Some(&wf32), None, 1e-5),
        xf16.rms_norm(Some(&wf32), 1e-5),
    ] {
        assert!(matches!(r, Err(Error::DTypeMismatch { .. })));
    }
    Ok(())
}

#[test]
fn group_norm_validation_empty_batch_and_composite_backward() -> Result<()> {
    let mut rng = Rng::seed(201);
    let x = Tensor::randn([2, 6, 3, 4], 0.1, 1.2, &mut rng);
    let bad_w = Tensor::ones([5]);
    assert!(Tensor::zeros([2, 6, 3]).group_norm(2, None, None, 1e-5).is_err());
    assert!(x.group_norm(0, None, None, 1e-5).is_err());
    assert!(x.group_norm(4, None, None, 1e-5).is_err());
    assert!(Tensor::zeros([2, 0, 3, 4]).group_norm(1, None, None, 1e-5).is_err());
    assert!(Tensor::zeros([2, 6, 0, 4]).group_norm(2, None, None, 1e-5).is_err());
    assert!(x.group_norm(2, None, None, -1e-5).is_err());
    assert!(x.group_norm(2, None, None, f32::NAN).is_err());
    assert!(x.group_norm(2, Some(&bad_w), None, 1e-5).is_err());
    assert!(x.group_norm(2, None, Some(&bad_w), 1e-5).is_err());
    assert!(matches!(
        x.group_norm(2, Some(&Tensor::ones([6]).to_dtype(DType::F16)?), None, 1e-5),
        Err(Error::DTypeMismatch { .. })
    ));

    // Empty batch forward + backward produces zero gradients for weight and bias.
    let (empty, w, b) = (
        Tensor::zeros([0, 6, 3, 4]).requires_grad_(),
        Tensor::ones([6]).requires_grad_(),
        Tensor::zeros([6]).requires_grad_(),
    );
    let y = empty.group_norm(2, Some(&w), Some(&b), 1e-5)?;
    let g = y.backward_with(&Tensor::zeros([0, 6, 3, 4]))?;
    assert_eq!(
        (y.dims(), v1(g.get(&w).unwrap()), v1(g.get(&b).unwrap())),
        (&[0, 6, 3, 4][..], vec![0.0; 6], vec![0.0; 6])
    );

    // Composite backward fallback agrees with autograd through the composite forward.
    let (w, b, go) = (
        Tensor::randn([6], 1.0, 0.3, &mut rng).requires_grad_(),
        Tensor::randn([6], 0.0, 0.2, &mut rng).requires_grad_(),
        Tensor::randn([2, 6, 3, 4], 0.0, 1.0, &mut rng),
    );
    let xl = x.detach().requires_grad_();
    let gr = xl.group_norm(2, Some(&w), Some(&b), 1e-5)?.backward_with(&go)?;
    let xg = x.reshape([4, 36])?;
    let mean = xg.mean(-1, false)?.reshape([4, 1])?;
    let rstd = xg.sub(&mean)?.square()?.mean(-1, false)?.add_scalar(1e-5)?.rsqrt()?.reshape([4, 1])?;
    let stats = Tensor::cat(&[&mean, &rstd, &Tensor::ones([4, 1])], 1)?;
    let comp =
        super::group_norm_backward_composite(&x, &go, 2, Some(&w), Some(&b), &stats, (true, true, true))?;
    for (a, b_ref) in [
        (comp[0].as_ref().unwrap(), gr.get(&xl).unwrap()),
        (comp[1].as_ref().unwrap(), gr.get(&w).unwrap()),
        (comp[2].as_ref().unwrap(), gr.get(&b).unwrap()),
    ] {
        assert!(v1(a).iter().zip(v1(b_ref)).all(|(u, v)| (u - v).abs() < 1e-5));
    }

    // Affine-only composite backward (`need_x = false`) omits `dx` while matching `dw`/`db`.
    let comp_affine =
        super::group_norm_backward_composite(&x, &go, 2, Some(&w), Some(&b), &stats, (false, true, true))?;
    assert!(comp_affine[0].is_none());
    assert!(
        v1(comp_affine[1].as_ref().unwrap())
            .iter()
            .zip(v1(gr.get(&w).unwrap()))
            .all(|(u, v)| (u - v).abs() < 1e-5)
    );
    assert!(
        v1(comp_affine[2].as_ref().unwrap())
            .iter()
            .zip(v1(gr.get(&b).unwrap()))
            .all(|(u, v)| (u - v).abs() < 1e-5)
    );

    // Empty batch composite backward returns zero grads.
    let empty_comp = super::group_norm_backward_composite(
        &Tensor::zeros([0, 6, 3, 4]),
        &Tensor::zeros([0, 6, 3, 4]),
        2,
        Some(&w),
        Some(&b),
        &Tensor::zeros([0, 3]),
        (true, true, true),
    )?;
    assert_eq!(empty_comp[0].as_ref().unwrap().dims(), &[0, 6, 3, 4]);
    assert_eq!(v1(empty_comp[1].as_ref().unwrap()), vec![0.0; 6]);
    assert_eq!(v1(empty_comp[2].as_ref().unwrap()), vec![0.0; 6]);
    Ok(())
}

#[test]
fn group_norm_film_act_validation_gradcheck_and_composite_backward() -> Result<()> {
    let mut rng = Rng::seed(301);
    let x = Tensor::randn([2, 4, 2, 3], 0.1, 0.9, &mut rng);
    let w = Tensor::randn([4], 1.0, 0.25, &mut rng);
    let b = Tensor::randn([4], 0.0, 0.2, &mut rng);
    let fs = Tensor::randn([2, 4], 0.0, 0.3, &mut rng);
    let fb = Tensor::randn([2, 4], 0.0, 0.3, &mut rng);
    let go = Tensor::randn([2, 4, 2, 3], 0.0, 1.0, &mut rng);

    // Validation rejects bad FiLM shapes and F16 params on F32 input.
    assert!(
        x.group_norm_film_act(2, None, None, Some(&Tensor::zeros([2, 5])), None, 1e-5, NormAct::Gelu)
            .is_err()
    );
    assert!(
        x.group_norm_film_act(2, None, None, None, Some(&Tensor::zeros([2, 4, 2, 1])), 1e-5, NormAct::Silu)
            .is_err()
    );
    assert!(matches!(
        x.group_norm_film_act(2, None, None, Some(&fs.to_dtype(DType::F16)?), None, 1e-5, NormAct::Gelu),
        Err(Error::DTypeMismatch { .. })
    ));

    // Finite-difference gradient check across all NormAct modes with and without FiLM ([N, C] and [N, C, 1, 1]).
    for act in [NormAct::None, NormAct::Gelu, NormAct::Silu] {
        // GroupNorm + Act (no FiLM)
        grad_check(
            |xs| xs[0].group_norm_act(2, Some(&xs[1]), Some(&xs[2]), 1e-5, act),
            &[x.clone(), w.clone(), b.clone()],
        )?;
        // GroupNorm + FiLM ([N, C]) + Act
        grad_check(
            |xs| {
                xs[0].group_norm_film_act(
                    2,
                    Some(&xs[1]),
                    Some(&xs[2]),
                    Some(&xs[3]),
                    Some(&xs[4]),
                    1e-5,
                    act,
                )
            },
            &[x.clone(), w.clone(), b.clone(), fs.clone(), fb.clone()],
        )?;
        // GroupNorm + FiLM ([N, C, 1, 1]) + Act
        let (fs4, fb4) = (fs.reshape([2, 4, 1, 1])?, fb.reshape([2, 4, 1, 1])?);
        grad_check(
            |xs| {
                xs[0].group_norm_film_act(
                    2,
                    Some(&xs[1]),
                    Some(&xs[2]),
                    Some(&xs[3]),
                    Some(&xs[4]),
                    1e-5,
                    act,
                )
            },
            &[x.clone(), w.clone(), b.clone(), fs4, fb4],
        )?;
    }

    // Composite backward matches autograd across all NormAct modes, both [N, C] and [N, C, 1, 1], and selective `need`.
    let xg = x.reshape([4, 12])?;
    let mean = xg.mean(-1, false)?.reshape([4, 1])?;
    let rstd = xg.sub(&mean)?.square()?.mean(-1, false)?.add_scalar(1e-5)?.rsqrt()?.reshape([4, 1])?;
    let stats = Tensor::cat(&[&mean, &rstd, &Tensor::ones([4, 1])], 1)?;
    for act in [NormAct::None, NormAct::Gelu, NormAct::Silu] {
        let (xl, wl, bl, fsl, fbl) = (
            x.detach().requires_grad_(),
            w.detach().requires_grad_(),
            b.detach().requires_grad_(),
            fs.detach().requires_grad_(),
            fb.detach().requires_grad_(),
        );
        let y = xl.group_norm_film_act(2, Some(&wl), Some(&bl), Some(&fsl), Some(&fbl), 1e-5, act)?;
        let gr = y.backward_with(&go)?;
        let comp = group_norm_film_act_backward_composite(
            &x,
            &go,
            2,
            Some(&w),
            Some(&b),
            Some(&fs),
            Some(&fb),
            &stats,
            act,
            [true; 5],
        )?;
        for (i, want) in [
            gr.get(&xl).unwrap(),
            gr.get(&wl).unwrap(),
            gr.get(&bl).unwrap(),
            gr.get(&fsl).unwrap(),
            gr.get(&fbl).unwrap(),
        ]
        .into_iter()
        .enumerate()
        {
            let got = comp[i].as_ref().unwrap();
            assert_eq!(got.dims(), want.dims());
            assert!(
                v1(got).iter().zip(v1(want)).all(|(u, v)| (u - v).abs() < 1e-5),
                "act={act:?} idx={i} mismatch"
            );
        }
    }

    // Empty batch forward + backward (including composite backward) produces zero grads with matching shapes.
    let (empty, wl, bl, fsl, fbl) = (
        Tensor::zeros([0, 4, 2, 3]).requires_grad_(),
        Tensor::ones([4]).requires_grad_(),
        Tensor::zeros([4]).requires_grad_(),
        Tensor::zeros([0, 4]).requires_grad_(),
        Tensor::zeros([0, 4, 1, 1]).requires_grad_(),
    );
    let y0 =
        empty.group_norm_film_act(2, Some(&wl), Some(&bl), Some(&fsl), Some(&fbl), 1e-5, NormAct::Gelu)?;
    let g0 = y0.backward_with(&Tensor::zeros([0, 4, 2, 3]))?;
    assert_eq!(y0.dims(), &[0, 4, 2, 3]);
    assert_eq!(v1(g0.get(&wl).unwrap()), vec![0.0; 4]);
    assert_eq!(v1(g0.get(&bl).unwrap()), vec![0.0; 4]);
    assert_eq!(g0.get(&fsl).unwrap().dims(), &[0, 4]);
    assert_eq!(g0.get(&fbl).unwrap().dims(), &[0, 4, 1, 1]);

    let comp0 = group_norm_film_act_backward_composite(
        &empty,
        &Tensor::zeros([0, 4, 2, 3]),
        2,
        Some(&wl),
        Some(&bl),
        Some(&fsl),
        Some(&fbl),
        &Tensor::zeros([0, 3]),
        NormAct::Silu,
        [true; 5],
    )?;
    assert_eq!(comp0[0].as_ref().unwrap().dims(), &[0, 4, 2, 3]);
    assert_eq!(v1(comp0[1].as_ref().unwrap()), vec![0.0; 4]);
    assert_eq!(v1(comp0[2].as_ref().unwrap()), vec![0.0; 4]);
    assert_eq!(comp0[3].as_ref().unwrap().dims(), &[0, 4]);
    assert_eq!(comp0[4].as_ref().unwrap().dims(), &[0, 4, 1, 1]);
    Ok(())
}

#[test]
fn f16_backend_with_f32_only_norm_hooks_falls_back_cleanly() -> Result<()> {
    use std::sync::Arc;

    use crate::backend::{BinaryOp, ReduceOp, UnaryOp, register_backend};
    use crate::{Device, DeviceStorage};

    /// Stub backend claiming F16 compute while its norm hooks reject F16 (like a downstream F32-only norm backend).
    struct F32NormOnlyBackend(Device);
    impl F32NormOnlyBackend {
        fn wrap(&self, s: Storage) -> Storage {
            let Storage::Cpu(c) = s else { unreachable!() };
            Storage::Device(DeviceStorage::new(self.0, c.dtype(), c.len(), c))
        }
        fn unwrap(&self, s: &Storage) -> Storage {
            match s {
                Storage::Device(d) => Storage::Cpu(d.downcast_ref::<CpuStorage>().unwrap().clone()),
                Storage::Cpu(c) => Storage::Cpu(c.clone()),
            }
        }
    }
    impl Backend for F32NormOnlyBackend {
        fn name(&self) -> &'static str {
            "f32-norm-only"
        }
        fn computes_f16(&self) -> bool {
            true
        }
        fn full(&self, _d: Device, dtype: DType, len: usize, value: f64) -> Result<Storage> {
            Ok(self.wrap(CpuBackend.full(Device::Cpu, dtype, len, value)?))
        }
        fn alloc_uninit(&self, _d: Device, dtype: DType, len: usize) -> Result<Storage> {
            Ok(self.wrap(CpuBackend.alloc_uninit(Device::Cpu, dtype, len)?))
        }
        fn upload(&self, _d: Device, data: &CpuStorage) -> Result<Storage> {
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
        fn copy_into(&self, dst: &mut Storage, dst_layout: &Layout, src: View<'_>) -> Result<()> {
            let mut ds = self.unwrap(dst);
            let ss = self.unwrap(src.storage);
            CpuBackend.copy_into(&mut ds, dst_layout, View::new(&ss, src.layout))?;
            *dst = self.wrap(ds);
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
        fn layer_norm(
            &self,
            x: View<'_>,
            w: Option<View<'_>>,
            b: Option<View<'_>>,
            eps: f32,
        ) -> Result<(Storage, Storage, Storage)> {
            if x.storage.dtype() != DType::F32 {
                return Err(Error::UnsupportedDType { op: "layer_norm", dtype: x.storage.dtype() });
            }
            let xs = self.unwrap(x.storage);
            let ws = w.map(|v| (self.unwrap(v.storage), v.layout));
            let bs = b.map(|v| (self.unwrap(v.storage), v.layout));
            let (y, m, r) = CpuBackend.layer_norm(
                View::new(&xs, x.layout),
                ws.as_ref().map(|(s, l)| View::new(s, l)),
                bs.as_ref().map(|(s, l)| View::new(s, l)),
                eps,
            )?;
            Ok((self.wrap(y), self.wrap(m), self.wrap(r)))
        }
        fn layer_norm_backward(
            &self,
            x: View<'_>,
            grad: View<'_>,
            w: Option<View<'_>>,
            mean: View<'_>,
            rstd: View<'_>,
            need_w: bool,
            need_b: bool,
        ) -> Result<(Storage, Option<Storage>, Option<Storage>)> {
            if x.storage.dtype() != DType::F32 {
                return Err(Error::UnsupportedDType { op: "layer_norm_backward", dtype: x.storage.dtype() });
            }
            let (xs, gs, ms, rs) = (
                self.unwrap(x.storage),
                self.unwrap(grad.storage),
                self.unwrap(mean.storage),
                self.unwrap(rstd.storage),
            );
            let ws = w.map(|v| (self.unwrap(v.storage), v.layout));
            let (dx, dw, db) = CpuBackend.layer_norm_backward(
                View::new(&xs, x.layout),
                View::new(&gs, grad.layout),
                ws.as_ref().map(|(s, l)| View::new(s, l)),
                View::new(&ms, mean.layout),
                View::new(&rs, rstd.layout),
                need_w,
                need_b,
            )?;
            Ok((self.wrap(dx), dw.map(|s| self.wrap(s)), db.map(|s| self.wrap(s))))
        }
        fn rms_norm(&self, x: View<'_>, w: Option<View<'_>>, eps: f32) -> Result<(Storage, Storage)> {
            if x.storage.dtype() != DType::F32 {
                return Err(Error::DTypeMismatch {
                    op: "rms_norm",
                    expected: DType::F32,
                    got: x.storage.dtype(),
                });
            }
            let xs = self.unwrap(x.storage);
            let ws = w.map(|v| (self.unwrap(v.storage), v.layout));
            let (y, r) = CpuBackend.rms_norm(
                View::new(&xs, x.layout),
                ws.as_ref().map(|(s, l)| View::new(s, l)),
                eps,
            )?;
            Ok((self.wrap(y), self.wrap(r)))
        }
        fn rms_norm_backward(
            &self,
            x: View<'_>,
            grad: View<'_>,
            w: Option<View<'_>>,
            rstd: View<'_>,
            need_w: bool,
        ) -> Result<(Storage, Option<Storage>)> {
            if x.storage.dtype() != DType::F32 {
                return Err(Error::DTypeMismatch {
                    op: "rms_norm_backward",
                    expected: DType::F32,
                    got: x.storage.dtype(),
                });
            }
            let (xs, gs, rs) = (self.unwrap(x.storage), self.unwrap(grad.storage), self.unwrap(rstd.storage));
            let ws = w.map(|v| (self.unwrap(v.storage), v.layout));
            let (dx, dw) = CpuBackend.rms_norm_backward(
                View::new(&xs, x.layout),
                View::new(&gs, grad.layout),
                ws.as_ref().map(|(s, l)| View::new(s, l)),
                View::new(&rs, rstd.layout),
                need_w,
            )?;
            Ok((self.wrap(dx), dw.map(|s| self.wrap(s))))
        }
        fn group_norm(
            &self,
            x: View<'_>,
            _num_groups: usize,
            _w: Option<View<'_>>,
            _b: Option<View<'_>>,
            _eps: f32,
        ) -> Result<(Storage, Storage)> {
            if x.storage.dtype() != DType::F32 {
                return Err(Error::UnsupportedDType { op: "group_norm", dtype: x.storage.dtype() });
            }
            Err(Error::NotSupported { op: "group_norm", backend: self.name() })
        }
        fn group_norm_film_act(
            &self,
            x: View<'_>,
            _num_groups: usize,
            _w: Option<View<'_>>,
            _b: Option<View<'_>>,
            _fs: Option<View<'_>>,
            _fb: Option<View<'_>>,
            _eps: f32,
            _act: NormAct,
        ) -> Result<(Storage, Storage)> {
            if x.storage.dtype() != DType::F32 {
                return Err(Error::UnsupportedDType { op: "group_norm_film_act", dtype: x.storage.dtype() });
            }
            Err(Error::NotSupported { op: "group_norm_film_act", backend: self.name() })
        }
        fn layer_norm_adaln(
            &self,
            x: View<'_>,
            _w: Option<View<'_>>,
            _b: Option<View<'_>>,
            _sc: Option<View<'_>>,
            _sh: Option<View<'_>>,
            _eps: f32,
        ) -> Result<(Storage, Storage)> {
            if x.storage.dtype() != DType::F32 {
                return Err(Error::UnsupportedDType { op: "layer_norm_adaln", dtype: x.storage.dtype() });
            }
            Err(Error::NotSupported { op: "layer_norm_adaln", backend: self.name() })
        }
    }

    let dev = Device::Gpu(47);
    register_backend(dev, Arc::new(F32NormOnlyBackend(dev)))?;
    let mut rng = Rng::seed(205);
    let x2 = Tensor::randn([2, 6], 0.0, 1.0, &mut rng).to_dtype(DType::F16)?.to_dtype(DType::F32)?;
    let w2 = Tensor::randn([6], 1.0, 0.2, &mut rng);
    let b2 = Tensor::randn([6], 0.0, 0.2, &mut rng);
    let g2 = Tensor::randn([2, 6], 0.0, 1.0, &mut rng);

    let lift = |t: &Tensor, dt: DType| -> Result<Tensor> {
        Ok(t.to_device(dev)?.to_dtype(dt)?.detach().requires_grad_())
    };
    let (x_ln, w_ln, b_ln) = (lift(&x2, DType::F16)?, lift(&w2, DType::F32)?, lift(&b2, DType::F32)?);
    let y_ln = x_ln.layer_norm(Some(&w_ln), Some(&b_ln), 1e-5)?;
    assert_eq!(y_ln.dtype(), DType::F16);
    let ref_ln = x2.layer_norm(Some(&w2), Some(&b2), 1e-5)?;
    assert!(v1(&y_ln.to_dtype(DType::F32)?).iter().zip(v1(&ref_ln)).all(|(a, b)| (a - b).abs() < 3e-3));
    let gr_ln = y_ln.backward_with(&g2.to_device(dev)?.to_dtype(DType::F16)?)?;
    assert_eq!(
        (
            gr_ln.get(&x_ln).unwrap().dtype(),
            gr_ln.get(&w_ln).unwrap().dtype(),
            gr_ln.get(&b_ln).unwrap().dtype()
        ),
        (DType::F16, DType::F32, DType::F32)
    );

    let (x_r, w_r) = (lift(&x2, DType::F16)?, lift(&w2, DType::F32)?);
    let y_r = x_r.rms_norm(Some(&w_r), 1e-5)?;
    assert_eq!(y_r.dtype(), DType::F16);
    let ref_r = x2.rms_norm(Some(&w2), 1e-5)?;
    assert!(v1(&y_r.to_dtype(DType::F32)?).iter().zip(v1(&ref_r)).all(|(a, b)| (a - b).abs() < 3e-3));
    let gr_r = y_r.backward_with(&g2.to_device(dev)?.to_dtype(DType::F16)?)?;
    assert_eq!((gr_r.get(&x_r).unwrap().dtype(), gr_r.get(&w_r).unwrap().dtype()), (DType::F16, DType::F32));

    let x4 = Tensor::randn([2, 6, 2, 2], 0.0, 1.0, &mut rng).to_dtype(DType::F16)?.to_dtype(DType::F32)?;
    let g4 = Tensor::randn([2, 6, 2, 2], 0.0, 1.0, &mut rng);
    let fs2 = Tensor::randn([2, 6], 0.0, 0.2, &mut rng);
    let fb2 = Tensor::randn([2, 6], 0.0, 0.2, &mut rng);
    let (x_g, w_g, b_g) = (lift(&x4, DType::F16)?, lift(&w2, DType::F32)?, lift(&b2, DType::F32)?);
    let y_g = x_g.group_norm(2, Some(&w_g), Some(&b_g), 1e-5)?;
    assert_eq!(y_g.dtype(), DType::F16);
    let ref_g = x4.group_norm(2, Some(&w2), Some(&b2), 1e-5)?;
    assert!(v1(&y_g.to_dtype(DType::F32)?).iter().zip(v1(&ref_g)).all(|(a, b)| (a - b).abs() < 3e-3));
    let gr_g = y_g.backward_with(&g4.to_device(dev)?.to_dtype(DType::F16)?)?;
    assert_eq!(
        (gr_g.get(&x_g).unwrap().dtype(), gr_g.get(&w_g).unwrap().dtype(), gr_g.get(&b_g).unwrap().dtype()),
        (DType::F16, DType::F32, DType::F32)
    );

    let (x_f, w_f, b_f, fs_f, fb_f) = (
        lift(&x4, DType::F16)?,
        lift(&w2, DType::F32)?,
        lift(&b2, DType::F32)?,
        lift(&fs2, DType::F32)?,
        lift(&fb2, DType::F32)?,
    );
    let y_f =
        x_f.group_norm_film_act(2, Some(&w_f), Some(&b_f), Some(&fs_f), Some(&fb_f), 1e-5, NormAct::Gelu)?;
    assert_eq!(y_f.dtype(), DType::F16);
    let ref_f =
        x4.group_norm_film_act(2, Some(&w2), Some(&b2), Some(&fs2), Some(&fb2), 1e-5, NormAct::Gelu)?;
    assert!(v1(&y_f.to_dtype(DType::F32)?).iter().zip(v1(&ref_f)).all(|(a, b)| (a - b).abs() < 3e-3));
    let gr_f = y_f.backward_with(&g4.to_device(dev)?.to_dtype(DType::F16)?)?;
    assert_eq!(
        (
            gr_f.get(&x_f).unwrap().dtype(),
            gr_f.get(&w_f).unwrap().dtype(),
            gr_f.get(&b_f).unwrap().dtype(),
            gr_f.get(&fs_f).unwrap().dtype(),
            gr_f.get(&fb_f).unwrap().dtype(),
        ),
        (DType::F16, DType::F32, DType::F32, DType::F32, DType::F32)
    );

    let x3 = Tensor::randn([2, 3, 6], 0.0, 1.0, &mut rng).to_dtype(DType::F16)?.to_dtype(DType::F32)?;
    let g3 = Tensor::randn([2, 3, 6], 0.0, 1.0, &mut rng);
    let (x_a, w_a, b_a, sc_a, sh_a) = (
        lift(&x3, DType::F16)?,
        lift(&w2, DType::F32)?,
        lift(&b2, DType::F32)?,
        lift(&fs2, DType::F32)?,
        lift(&fb2, DType::F32)?,
    );
    let y_a = x_a.layer_norm_adaln(Some(&w_a), Some(&b_a), Some(&sc_a), Some(&sh_a), 1e-5)?;
    assert_eq!(y_a.dtype(), DType::F16);
    let ref_a = x3.layer_norm_adaln(Some(&w2), Some(&b2), Some(&fs2), Some(&fb2), 1e-5)?;
    assert!(v1(&y_a.to_dtype(DType::F32)?).iter().zip(v1(&ref_a)).all(|(a, b)| (a - b).abs() < 3e-3));
    let gr_a = y_a.backward_with(&g3.to_device(dev)?.to_dtype(DType::F16)?)?;
    assert_eq!(
        (
            gr_a.get(&x_a).unwrap().dtype(),
            gr_a.get(&w_a).unwrap().dtype(),
            gr_a.get(&b_a).unwrap().dtype(),
            gr_a.get(&sc_a).unwrap().dtype(),
            gr_a.get(&sh_a).unwrap().dtype(),
        ),
        (DType::F16, DType::F32, DType::F32, DType::F32, DType::F32)
    );
    Ok(())
}

#[test]
fn layer_norm_adaln_validation_empty_strided_and_grad_check() -> Result<()> {
    let mut rng = Rng::seed(209);
    let x = Tensor::randn([2, 3, 6], 0.1, 1.0, &mut rng);
    assert!(Tensor::randn([6], 0.0, 1.0, &mut rng).layer_norm_adaln(None, None, None, None, 1e-5).is_err());
    assert!(x.layer_norm_adaln(None, None, Some(&Tensor::zeros([3, 6])), None, 1e-5).is_err());
    assert!(x.layer_norm_adaln(None, None, None, Some(&Tensor::zeros([2, 2, 6])), 1e-5).is_err());
    assert!(x.layer_norm_adaln(None, None, Some(&Tensor::zeros([2, 5])), None, 1e-5).is_err());
    assert!(x.layer_norm_adaln(None, None, None, None, -1e-5).is_err());
    assert!(matches!(
        x.layer_norm_adaln(None, None, Some(&Tensor::zeros([2, 6]).to_dtype(DType::F16)?), None, 1e-5),
        Err(Error::DTypeMismatch { .. })
    ));

    // Empty batch B=0 and empty seq S=0 forward + backward.
    for (x_shape, m_shape) in [([0, 3, 6], [0, 6]), ([2, 0, 6], [2, 6])] {
        let (ex, ew, eb, esc, esh) = (
            Tensor::zeros(x_shape).requires_grad_(),
            Tensor::ones([6]).requires_grad_(),
            Tensor::zeros([6]).requires_grad_(),
            Tensor::zeros(m_shape).requires_grad_(),
            Tensor::zeros(m_shape).requires_grad_(),
        );
        let ey = ex.layer_norm_adaln(Some(&ew), Some(&eb), Some(&esc), Some(&esh), 1e-5)?;
        let egr = ey.backward_with(&Tensor::zeros(x_shape))?;
        assert_eq!(ey.dims(), x_shape);
        assert_eq!(v1(egr.get(&ew).unwrap()), vec![0.0; 6]);
        assert_eq!(v1(egr.get(&eb).unwrap()), vec![0.0; 6]);
        assert_eq!(v1(egr.get(&esc).unwrap()), vec![0.0; m_shape[0] * 6]);
        assert_eq!(v1(egr.get(&esh).unwrap()), vec![0.0; m_shape[0] * 6]);
    }

    // Finite-difference grad_check: non-affine + strided narrow AdaLNZero [B, 6*D] -> [B, 1, D],
    // affine + [B, D] FiLM slices, rank-2 [B, D], and non-contiguous transposed input.
    let w = Tensor::randn([6], 1.0, 0.25, &mut rng);
    let b = Tensor::randn([6], 0.0, 0.25, &mut rng);
    let proj6 = Tensor::randn([2, 36], 0.0, 0.25, &mut rng);
    let coeff = Tensor::randn([2, 3, 6], 0.0, 1.0, &mut rng);
    grad_check(
        |xs| {
            let sh = xs[1].narrow(1, 0, 6)?.reshape([2, 1, 6])?;
            let sc = xs[1].narrow(1, 6, 6)?.reshape([2, 1, 6])?;
            xs[0].layer_norm_adaln(None, None, Some(&sc), Some(&sh), 1e-5)?.mul(&coeff)?.sum_all()
        },
        &[x.clone(), proj6.clone()],
    )?;
    grad_check(
        |xs| {
            let sc = xs[3].narrow(1, 0, 6)?;
            let sh = xs[3].narrow(1, 6, 6)?;
            xs[0]
                .layer_norm_adaln(Some(&xs[1]), Some(&xs[2]), Some(&sc), Some(&sh), 1e-5)?
                .mul(&coeff)?
                .sum_all()
        },
        &[x.clone(), w.clone(), b.clone(), proj6.clone()],
    )?;

    // Non-contiguous transposed [3, 2, 6].transpose(0, 1) -> [2, 3, 6].
    let xt = Tensor::randn([3, 2, 6], 0.0, 1.0, &mut rng);
    let sc = Tensor::randn([2, 6], 0.0, 0.25, &mut rng);
    let sh = Tensor::randn([2, 6], 0.0, 0.25, &mut rng);
    grad_check(
        |xs| {
            xs[0]
                .transpose(0, 1)?
                .layer_norm_adaln(None, None, Some(&xs[1]), Some(&xs[2]), 1e-5)?
                .mul(&coeff)?
                .sum_all()
        },
        &[xt, sc.clone(), sh.clone()],
    )?;

    // Rank-2 [B, D] with [B, D] scale/shift.
    let x2 = Tensor::randn([2, 6], 0.0, 1.0, &mut rng);
    let c2 = Tensor::randn([2, 6], 0.0, 1.0, &mut rng);
    grad_check(
        |xs| xs[0].layer_norm_adaln(None, None, Some(&xs[1]), Some(&xs[2]), 1e-5)?.mul(&c2)?.sum_all(),
        &[x2, sc.clone(), sh.clone()],
    )?;

    // Composite backward matches forward autograd directly.
    let (xr, wr, br, scr, shr) = (
        x.detach().requires_grad_(),
        w.detach().requires_grad_(),
        b.detach().requires_grad_(),
        sc.detach().requires_grad_(),
        sh.detach().requires_grad_(),
    );
    let yr = xr.layer_norm_adaln(Some(&wr), Some(&br), Some(&scr), Some(&shr), 1e-5)?;
    let gr = yr.backward_with(&coeff)?;
    let mean = x.mean(-1, true)?;
    let diff = x.sub(&mean)?;
    let rstd = diff.square()?.mean(-1, true)?.add_scalar(1e-5)?.rsqrt()?;
    let stats = Tensor::cat(&[mean.reshape([6, 1])?, rstd.reshape([6, 1])?], 1)?;
    let comp = layer_norm_adaln_backward_composite(
        &x,
        &coeff,
        Some(&w),
        Some(&b),
        Some(&sc),
        Some(&sh),
        &stats,
        [true; 5],
    )?;
    for (got, want) in [
        (comp[0].as_ref().unwrap(), gr.get(&xr).unwrap()),
        (comp[1].as_ref().unwrap(), gr.get(&wr).unwrap()),
        (comp[2].as_ref().unwrap(), gr.get(&br).unwrap()),
        (comp[3].as_ref().unwrap(), gr.get(&scr).unwrap()),
        (comp[4].as_ref().unwrap(), gr.get(&shr).unwrap()),
    ] {
        assert!(v1(got).iter().zip(v1(want)).all(|(a, b)| (a - b).abs() < 1e-5));
    }
    Ok(())
}
