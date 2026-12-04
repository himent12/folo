//! Half-precision compute through the folo-core backend against the f32 CPU reference on f16-rounded inputs.

use folo_core::backend::UnaryOp as U;
use folo_core::{DType, Device, Error, Result, Tensor, no_grad};

use super::backend::{assert_close_t, dev, randn};
use super::{dev16, f32_v, on_dev, on16, q_tensor, register_private_dev, trace_with};

type Op1 = (f32, f32, fn(&Tensor) -> Result<Tensor>);
type OpN = (f32, f32, fn(&[Tensor]) -> Result<Tensor>);
type OpN1 = fn(&[Tensor]) -> Result<Tensor>;
type ViewFn = fn(&Tensor) -> Tensor;

#[track_caller]
fn c16<F: Fn(&[Tensor]) -> Result<Tensor>>(dev: Device, ins: &[Tensor], (a, r): (f32, f32), f: F) {
    let _g = no_grad();
    let (cpu, gpu): (Vec<_>, Vec<_>) = ins
        .iter()
        .map(|t| {
            if t.dtype() == DType::F32 {
                (q_tensor(t), on16(t.clone(), dev))
            } else {
                (t.clone(), on_dev(t.clone(), dev))
            }
        })
        .unzip();
    let (yc, yg) = (f(&cpu).unwrap(), f(&gpu).unwrap());
    let want = if yc.dtype() == DType::F32 { DType::F16 } else { yc.dtype() };
    assert!(yg.device().is_gpu() && yg.dtype() == want);
    let yg = if want == DType::F16 { yg.to_dtype(DType::F32).unwrap() } else { yg };
    assert_close_t(&yg, &yc, a, r, "f16");
}

#[track_caller]
fn c1<F: Fn(&Tensor) -> Result<Tensor>>(dev: Device, x: &Tensor, tol: (f32, f32), f: F) {
    c16(dev, std::slice::from_ref(x), tol, |t| f(&t[0]));
}

#[test]
fn backend_reports_f16_compute() {
    let dev = dev!();
    assert_eq!(folo_core::backend::computes_f16(dev), crate::context_for(dev).unwrap().caps().shader_f16);
    assert!(!folo_core::backend::computes_f16(Device::Cpu));
}

#[test]
fn cpu_refuses_f16_compute() {
    let x = Tensor::ones([4]).to_dtype(DType::F16).unwrap();
    assert!(matches!(x.exp(), Err(Error::DTypeMismatch { .. })));
    assert!(matches!(x.add(&x), Err(Error::DTypeMismatch { .. })) && f32_v(&x) == [1.0; 4]);
}

#[test]
fn unary_ops() {
    let dev = dev16!();
    let ops = [
        U::Silu,
        U::Gelu,
        U::Sigmoid,
        U::Exp,
        U::Relu,
        U::Tanh,
        U::MulScalar(0.37),
        U::AddScalar(-1.5),
        U::Neg,
    ];
    for shape in [&[8usize, 64][..], &[3, 37], &[5, 7, 9]] {
        let x = randn(shape, 1);
        ops.into_iter().for_each(|op| c1(dev, &x, (1e-4, 1e-3), |t| t.unary(op)));
        c1(dev, &x, (1e-4, 1e-3), |t| t.transpose(0, 1)?.silu());
    }
}

#[test]
fn binary_ops_broadcast_and_compare() {
    let dev = dev16!();
    let ins = [randn(&[2, 6, 5, 7], 2), randn(&[1, 6, 1, 1], 3), randn(&[2, 6, 5, 7], 4)];
    let cases: [OpN; 6] = [
        (1e-4, 1e-3, |t| t[0].add(&t[2])),
        (1e-4, 1e-3, |t| t[0].mul(&t[1])),
        (1e-4, 1e-3, |t| t[0].transpose(2, 3)?.sub(&t[2].transpose(2, 3)?)),
        (0.0, 0.0, |t| t[0].gt(&t[2])),
        (1e-4, 1e-3, |t| t[0].gt(&t[2])?.to_dtype(DType::F32)?.where_cond(&t[0], &t[2])),
        (1e-4, 1e-3, |t| t[0].gt_scalar(0.25)?.mul(&t[0])),
    ];
    cases.into_iter().for_each(|(a, r, f)| c16(dev, &ins, (a, r), f));
    let ins4 =
        [randn(&[2, 5, 8, 8], 40), randn(&[2, 5, 8, 8], 41), randn(&[1, 5, 1, 1], 42), randn(&[1], 43)];
    let vec4: [OpN1; 4] = [
        |t| t[0].add(&t[2])?.mul(&t[3]),
        |t| t[0].gt(&t[1])?.to_dtype(DType::U8)?.where_cond(&t[0], &t[1]),
        |t| t[2].gt_scalar(0.0)?.to_dtype(DType::U8)?.where_cond(&t[0], &t[2]),
        |t| t[0].gt_scalar(0.0)?.to_dtype(DType::F32)?.where_cond(&t[2], &t[1]),
    ];
    vec4.into_iter().for_each(|f| c16(dev, &ins4, (1e-4, 1e-3), f));
}

#[test]
fn mixed_dtypes_are_refused() {
    let dev = dev16!();
    let a = on_dev(Tensor::ones([4]), dev);
    let h = a.to_dtype(DType::F16).unwrap();
    assert!(matches!(a.add(&h), Err(Error::DTypeMismatch { .. })));
    assert!(matches!(h.matmul(&a.reshape([4, 1]).unwrap()), Err(Error::DTypeMismatch { .. })));
}

#[test]
fn reductions_accumulate_in_f32() {
    let (dev, x) = (dev16!(), randn(&[3, 50, 41], 5));
    let cases: [Op1; 6] = [
        (1e-3, 2e-3, |t| t.sum(2, false)),
        (1e-3, 2e-3, |t| t.sum(1, true)),
        (0.0, 1e-3, |t| t.max(1, false)),
        (0.0, 1e-3, |t| t.min(0, false)),
        (1e-3, 2e-3, |t| t.mean([0, 2], false)),
        (0.0, 0.0, |t| t.argmax(2, false)),
    ];
    cases.into_iter().for_each(|(a, r, f)| c1(dev, &x, (a, r), f));
    c1(dev, &Tensor::ones([2, 20000]), (0.0, 1e-3), |t| t.sum(1, false));
    let vals = [40000.0f32, 40000., 40000., 40000., -40000., -40000., -40000., -40000.];
    c1(dev, &Tensor::from_slice(&vals, [2, 2, 2]).unwrap(), (0.0, 0.0), |t| t.sum([0, 2], false));
    let many = Tensor::ones([100_000]);
    c1(dev, &many, (0.0, 1e-3), |t| t.mean_all());
    c1(dev, &many, (0.0, 1e-3), |t| t.add_scalar(0.0)?.var(0, false, false));
}

#[test]
fn softmax_rows_and_columns() {
    let dev = dev16!();
    let x = randn(&[4, 3, 33], 6).mul_scalar(4.0).unwrap();
    let long_row = randn(&[2, 1057], 16).mul_scalar(4.0).unwrap();
    let tall_col = randn(&[2, 48, 17], 17).mul_scalar(4.0).unwrap();
    for (t, dim) in [(&x, -1), (&x, 1), (&long_row, -1), (&tall_col, 1)] {
        c1(dev, t, (1e-4, 1e-3), |x| x.softmax(dim));
        c1(dev, t, (2e-3, 1e-3), |x| x.log_softmax(dim));
    }
}

#[test]
fn attention_shaped_matmul() {
    let (dev, kd, hd) = (dev16!(), 16, 32);
    c1(dev, &randn(&[2, 2, 2 * kd + hd, 100], 7), (2e-3, 2e-3), |t| {
        let (q, k, v) = (t.narrow(2, 0, kd)?, t.narrow(2, kd, kd)?, t.narrow(2, 2 * kd, hd)?);
        let attn = q.transpose(2, 3)?.matmul(&k)?.mul_scalar((kd as f32).powf(-0.5))?.softmax(-1)?;
        v.matmul(&attn.transpose(2, 3)?)
    });
    c16(dev, &[randn(&[3, 17, 29], 8), randn(&[29, 11], 9)], (2e-3, 2e-3), |t| t[0].matmul(&t[1]));
}

#[test]
fn convolutions_with_fused_epilogues() {
    let (dev, x) = (dev16!(), randn(&[2, 16, 19, 23], 10));
    let cfgs = [(24, 3, 1, 1, 1), (32, 3, 2, 1, 1), (8, 1, 1, 1, 0), (16, 3, 1, 16, 1), (32, 3, 1, 16, 1)];
    for (o, k, s, g, p) in cfgs {
        let ins = [x.clone(), randn(&[o, 16 / g, k, k], 11).mul_scalar(0.2).unwrap(), randn(&[o], 12)];
        let params = folo_core::Conv2dParams { stride: [s; 2], padding: [p; 2], dilation: [1; 2], groups: g };
        c16(dev, &ins, (3e-3, 2e-3), |t| t[0].conv2d_act(&t[1], Some(&t[2]), &params, Some(U::Silu)));
        c16(dev, &ins, (3e-3, 2e-3), |t| t[0].conv2d_with(&t[1], Some(&t[2]), &params));
    }
    let ins = [randn(&[2, 8, 10, 10], 13), randn(&[2, 5, 10, 10], 14), randn(&[6, 13, 1, 1], 15)];
    let dp = folo_core::Conv2dParams::default();
    c16(dev, &ins, (3e-3, 2e-3), |t| {
        Tensor::conv2d_act_cat(&[&t[0], &t[1]], &t[2], None, &dp, Some(U::Silu))
    });
}

#[test]
fn pooling_upsample_and_concat() {
    let (dev, x) = (dev16!(), randn(&[2, 5, 13, 11], 16));
    let cases: [Op1; 5] = [
        (0.0, 0.0, |t| t.max_pool2d(5, 1, 2)),
        (0.0, 0.0, |t| t.max_pool2d(2, 2, 0)),
        (1e-4, 1e-3, |t| t.avg_pool2d(3, 2, 1)),
        (1e-4, 1e-3, |t| t.adaptive_avg_pool2d([3, 2])),
        (0.0, 0.0, |t| t.upsample_nearest2d(2)),
    ];
    cases.into_iter().for_each(|(a, r, f)| c1(dev, &x, (a, r), f));
    c16(dev, &[x.clone(), randn(&[2, 3, 13, 11], 17)], (0.0, 0.0), |t| Tensor::cat(&[&t[0], &t[1]], 1));
    c16(dev, &[x, randn(&[2, 5, 13, 3], 18)], (0.0, 0.0), |t| Tensor::cat(&[&t[0], &t[1]], 3));
}

#[test]
fn word_aligned_concat_and_slices() {
    let dev = dev!();
    let bytes = |t: &Tensor| t.to_cpu_storage().unwrap().as_bytes().to_vec();
    let views: [ViewFn; 3] = [
        |t| t.narrow(1, 2, 2).unwrap().contiguous().unwrap(),
        |t| t.reshape([2, 4, 4, 12]).unwrap().narrow(3, 4, 8).unwrap().contiguous().unwrap(),
        |t| t.narrow(3, 1, 5).unwrap().contiguous().unwrap(),
    ];
    for dt in [DType::F16, DType::U8] {
        let mk =
            |s: &[usize], seed| randn(s, seed).mul_scalar(20.0).unwrap().abs().unwrap().to_dtype(dt).unwrap();
        let (a, b) = (mk(&[2, 4, 8, 6], 30), mk(&[2, 3, 8, 6], 31));
        let (ga, gb) = (on_dev(a.clone(), dev), on_dev(b.clone(), dev));
        assert_eq!(bytes(&Tensor::cat(&[&ga, &gb], 1).unwrap()), bytes(&Tensor::cat(&[&a, &b], 1).unwrap()));
        views.into_iter().for_each(|f| assert_eq!(bytes(&f(&ga)), bytes(&f(&a))));
    }
}

#[test]
fn model_conversion_in_place() {
    let dev = dev16!();
    let x = on_dev(randn(&[3, 5], 19), dev);
    let (view, id) = (x.narrow(1, 1, 3).unwrap(), x.id());
    x.to_dtype_(DType::F16).unwrap();
    assert_eq!((x.id(), x.dtype(), view.dtype()), (id, DType::F16, DType::F16));
    let want = q_tensor(&randn(&[3, 5], 19)).narrow(1, 1, 3).unwrap();
    assert_close_t(&view.to_dtype(DType::F32).unwrap(), &want, 0.0, 0.0, "to_dtype_");
    assert!(randn(&[2], 20).requires_grad_().mul_scalar(2.0).unwrap().to_dtype_(DType::F16).is_err());
}

#[test]
fn gradients_in_f16() {
    let dev = dev16!();
    let x = on16(randn(&[1, 2, 6, 6], 21), dev).requires_grad_();
    let w = on16(randn(&[3, 2, 3, 3], 22), dev).requires_grad_();
    let g = x.conv2d(&w, None, 1, 1, 1, 1).unwrap().sum_all().unwrap().backward().unwrap();
    assert_eq!((g.get(&x).unwrap().dtype(), g.get(&w).unwrap().dtype()), (DType::F16, DType::F16));
    let gp = x.avg_pool2d(2, 2, 0).unwrap().sum_all().unwrap().backward().unwrap();
    assert_eq!(gp.get(&x).unwrap().dtype(), DType::F16);
    let err = x.adaptive_avg_pool2d([3, 3]).unwrap().sum_all().unwrap().backward().unwrap_err();
    assert!(matches!(err, Error::UnsupportedDType { dtype: DType::F16, .. }), "{err}");
}

#[test]
fn adapter_without_f16_falls_back_to_f32_errors() {
    use folo_core::backend::{Backend, Pool2dParams, View};
    use folo_core::{Layout, Shape};
    let _ = dev!();
    let opts = crate::GpuOptions { enable_f16: false, ..crate::GpuOptions::from_env() };
    let Ok(ctx) = crate::GpuContext::with_options(&opts) else { return };
    let d = Device::Gpu(7);
    crate::register(ctx.clone(), d).unwrap();
    assert!(!ctx.caps().shader_f16 && !folo_core::backend::computes_f16(d));
    let x = on16(Tensor::ones([8]), d);
    assert!(matches!(x.silu(), Err(Error::DTypeMismatch { .. })) && f32_v(&x) == [1.0; 8]);
    let backend = crate::GpuBackend::new(ctx, d);
    let (shape, p) =
        (Shape::new(&[1, 1, 4, 4]), Pool2dParams { kernel: [2, 2], stride: [2, 2], padding: [0, 0] });
    let buf = backend.full(d, DType::F16, shape.numel(), 2.0).unwrap();
    let pooled = backend.avg_pool2d(View::new(&buf, &Layout::contiguous(shape.clone())), &p).unwrap();
    assert_eq!((pooled.dtype(), pooled.len()), (DType::F16, 4));
    let lp = Layout::contiguous(Shape::new(&[1, 1, 2, 2]));
    let err = backend.avg_pool2d_backward(View::new(&pooled, &lp), &shape, &p).unwrap_err();
    assert!(matches!(err, Error::UnsupportedDType { dtype: DType::F16, .. }), "{err}");
}

#[test]
fn gpu_cat_uninit_accumulate_single_dispatch_and_amp_f16_cache() {
    let Some((ctx, d)) = register_private_dev(11) else { return };
    let (ca, cb) = (randn(&[2, 4, 8, 8], 90), randn(&[2, 3, 8, 8], 91));
    let (a, b) = (on_dev(ca.clone(), d), on_dev(cb.clone(), d));
    let (cat_g, names) = trace_with(&ctx, || Tensor::cat(&[&a, &b], 1).unwrap());
    assert!(!names.iter().any(|n| n.contains("fill")));
    assert_close_t(&cat_g, &Tensor::cat(&[&ca, &cb], 1).unwrap(), 0.0, 0.0, "uninit cat");

    let (x, c1, c2) =
        (on_dev(randn(&[4, 16], 92), d).requires_grad_(), randn(&[4, 16], 93), randn(&[4, 16], 94));
    let (k1, k2) = (on_dev(c1.clone(), d), on_dev(c2.clone(), d));
    let y = x.mul(&k1).unwrap().add(&x.mul(&k2).unwrap()).unwrap().sum_all().unwrap();
    let (grads, names) = trace_with(&ctx, || y.backward().unwrap());
    assert!(!names.iter().any(|n| n.contains("scatter")));
    assert_close_t(grads.get(&x).unwrap(), &c1.add(&c2).unwrap(), 1e-5, 1e-5, "fan-in");

    if !ctx.caps().shader_f16 {
        return;
    }
    let x_c = on16(randn(&[1, 8, 8, 8], 95), d);
    let w_c = on_dev(randn(&[16, 8, 3, 3], 96), d).requires_grad_();
    let b_c = on_dev(randn(&[16], 97), d).requires_grad_();
    let p = folo_core::Conv2dParams { stride: [1, 1], padding: [1, 1], dilation: [1, 1], groups: 1 };
    let casts = |f: &dyn Fn() -> Tensor| {
        let (t, ns) = trace_with(&ctx, f);
        (t, ns.iter().filter(|n| n.starts_with("cast")).count())
    };
    let _a = folo_core::autocast();
    let conv = || x_c.conv2d_with(&w_c, Some(&b_c), &p).unwrap();
    let ((y1, c1), (y2, c2)) = (casts(&conv), casts(&conv));
    assert!(c1 >= 2 && c2 == 0);
    assert_close_t(&y1.to_dtype(DType::F32).unwrap(), &y2.to_dtype(DType::F32).unwrap(), 0.0, 0.0, "cached");
    {
        let _ng = no_grad();
        let (ya, ca) = casts(&|| x_c.conv2d_act(&w_c, Some(&b_c), &p, Some(U::Silu)).unwrap());
        assert_eq!((ca, ya.dtype()), (0, DType::F16));
        w_c.mul_scalar_assign(0.5).unwrap();
    }
    let (y3, c3) = casts(&conv);
    assert!(c3 == 1 && f32_v(&y3) != f32_v(&y2));
    let (xm, wm) = (on16(randn(&[4, 16], 98), d), on_dev(randn(&[8, 16], 99), d).requires_grad_());
    let mm = || xm.matmul(&wm.t().unwrap()).unwrap();
    assert_eq!((casts(&mm).1, casts(&mm).1), (1, 0));
}
