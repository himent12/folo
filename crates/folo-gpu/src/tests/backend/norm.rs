//! Fused GPU `LayerNorm`, `RMSNorm`, and `softmax_backward` parity tests against CPU (forward + backward,
//! subgroup + portable fallback, `vec4` + scalar, cached + uncached, split-K param grads, and extreme values).

use folo_core::{DType, Tensor};

use super::fixtures::{assert_close_t, check, dev, randn};
use crate::kernels::FORCE_NO_SUBGROUPS;

struct ForceGuard(bool);
impl ForceGuard {
    fn set(v: bool) -> Self {
        Self(FORCE_NO_SUBGROUPS.replace(v))
    }
}
impl Drop for ForceGuard {
    fn drop(&mut self) {
        FORCE_NO_SUBGROUPS.set(self.0);
    }
}

#[test]
fn layer_norm_and_rms_norm_match_cpu() {
    let dev = dev!();
    // Covers: d=1, odd tails (3, 17, 1025), vec4 cached (4, 64, 768), vec4 uncached (4100),
    // multi-dim [2, 3, 19], and split-K dweight/dbias (outer=300 >= 256).
    let shapes: &[(&[usize], &str)] = &[
        (&[3, 1], "d=1"),
        (&[4, 3], "d=3 scalar"),
        (&[3, 4], "d=4 vec4"),
        (&[5, 17], "d=17 scalar"),
        (&[2, 3, 19], "3d scalar"),
        (&[2, 4, 8, 16], "4d vec4"),
        (&[3, 768], "d=768 vec4 cached"),
        (&[2, 1025], "d=1025 scalar uncached"),
        (&[2, 4100], "d=4100 vec4 uncached"),
        (&[300, 64], "outer=300 split-k vec4"),
        (&[300, 17], "outer=300 split-k scalar"),
    ];
    for (idx, &(shape, label)) in shapes.iter().enumerate() {
        let d = *shape.last().unwrap();
        let x = randn(shape, 300 + idx as u64 * 3);
        let w = randn(&[d], 301 + idx as u64 * 3).add_scalar(1.0).unwrap();
        let b = randn(&[d], 302 + idx as u64 * 3);
        let tol = if d > 1000 || shape[0] >= 256 { 2e-3 } else { 2e-4 };
        for portable in [false, true] {
            let _g = ForceGuard::set(portable);
            let tag = format!("{label} portable={portable}");
            check(dev, &[x.clone(), w.clone(), b.clone()], tol, 2e-4, &format!("ln wb {tag}"), |v| {
                v[0].layer_norm(Some(&v[1]), Some(&v[2]), 1e-5)
            });
            check(dev, &[x.clone(), w.clone()], tol, 2e-4, &format!("rms w {tag}"), |v| {
                v[0].rms_norm(Some(&v[1]), 1e-5)
            });
        }
    }

    // Optional weight / bias combinations and non-contiguous transposed inputs.
    let x = randn(&[5, 12], 401);
    let w = randn(&[12], 402).add_scalar(1.0).unwrap();
    let b = randn(&[12], 403);
    check(dev, std::slice::from_ref(&x), 1e-4, 1e-4, "ln none", |v| v[0].layer_norm(None, None, 1e-5));
    check(dev, &[x.clone(), w.clone()], 1e-4, 1e-4, "ln w-only", |v| {
        v[0].layer_norm(Some(&v[1]), None, 1e-5)
    });
    check(dev, &[x.clone(), b.clone()], 1e-4, 1e-4, "ln b-only", |v| {
        v[0].layer_norm(None, Some(&v[1]), 1e-5)
    });
    check(dev, std::slice::from_ref(&x), 1e-4, 1e-4, "rms none", |v| v[0].rms_norm(None, 1e-5));
    let xt = randn(&[7, 12], 404);
    let wt = randn(&[7], 405).add_scalar(1.0).unwrap();
    let bt = randn(&[7], 406);
    check(dev, &[xt.clone(), wt.clone(), bt.clone()], 1e-4, 1e-4, "ln transposed", |v| {
        v[0].t()?.layer_norm(Some(&v[1]), Some(&v[2]), 1e-5)
    });
    check(dev, &[xt, wt], 1e-4, 1e-4, "rms transposed", |v| v[0].t()?.rms_norm(Some(&v[1]), 1e-5));

    // Selective requires_grad: only bias, only weight, only x (exercises single-param `norm_bwd_param` paths).
    for (need_w, need_b) in [(true, false), (false, true), (false, false)] {
        for rows in [4usize, 300usize] {
            let x = randn(&[rows, 16], 410 + rows as u64);
            let w = randn(&[16], 411);
            let b = randn(&[16], 412);
            let g_out = randn(&[rows, 16], 413);
            let run = |d: folo_core::Device| {
                let xd = x.to_device(d).unwrap().detach().requires_grad_();
                let mut wd = w.to_device(d).unwrap().detach();
                let mut bd = b.to_device(d).unwrap().detach();
                if need_w {
                    wd = wd.requires_grad_();
                }
                if need_b {
                    bd = bd.requires_grad_();
                }
                let y = xd.layer_norm(Some(&wd), Some(&bd), 1e-5).unwrap();
                let gr = y.backward_with(&g_out.to_device(d).unwrap()).unwrap();
                (
                    gr.get(&xd).unwrap().clone(),
                    need_w.then(|| gr.get(&wd).unwrap().clone()),
                    need_b.then(|| gr.get(&bd).unwrap().clone()),
                )
            };
            let (dxc, dwc, dbc) = run(folo_core::Device::Cpu);
            let (dxg, dwg, dbg) = run(dev);
            assert_close_t(&dxg, &dxc, 5e-4, 2e-4, &format!("ln sel dx rows={rows} {need_w}/{need_b}"));
            if let (Some(a), Some(b)) = (dwg, dwc) {
                assert_close_t(&a, &b, 1e-3, 2e-4, &format!("ln sel dw rows={rows}"));
            }
            if let (Some(a), Some(b)) = (dbg, dbc) {
                assert_close_t(&a, &b, 1e-3, 2e-4, &format!("ln sel db rows={rows}"));
            }
        }
    }
}

#[test]
fn layer_norm_and_rms_norm_edge_cases() {
    let dev = dev!();
    // 1. Empty outer batch: zero-length y/dx and zero dweight/dbias.
    for d in [6usize, 8usize] {
        let x = Tensor::zeros([0, d]).to_device(dev).unwrap().detach().requires_grad_();
        let w = Tensor::ones([d]).to_device(dev).unwrap().detach().requires_grad_();
        let b = Tensor::zeros([d]).to_device(dev).unwrap().detach().requires_grad_();
        let y = x.layer_norm(Some(&w), Some(&b), 1e-5).unwrap();
        assert_eq!(y.dims(), &[0, d]);
        let gr = y.backward_with(&Tensor::zeros([0, d]).to_device(dev).unwrap()).unwrap();
        assert_eq!(gr.get(&w).unwrap().to_vec::<f32>().unwrap(), vec![0.0; d]);
        assert_eq!(gr.get(&b).unwrap().to_vec::<f32>().unwrap(), vec![0.0; d]);

        let yr = x.rms_norm(Some(&w), 1e-5).unwrap();
        let gr2 = yr.backward_with(&Tensor::zeros([0, d]).to_device(dev).unwrap()).unwrap();
        assert_eq!(gr2.get(&w).unwrap().to_vec::<f32>().unwrap(), vec![0.0; d]);
    }

    // 2. Large-offset translation invariance (`sum(dx) == 0` even when `mean` rounds in f32).
    let big = Tensor::from_slice(&[100_000_000.0f32, 100_000_008.0], [2]).unwrap();
    let big_g = big.to_device(dev).unwrap().detach().requires_grad_();
    let g_ln = big_g.layer_norm(None, None, 0.0).unwrap().sum_all().unwrap().backward().unwrap();
    let dx = g_ln.get(&big_g).unwrap().to_vec::<f32>().unwrap();
    assert!((dx[0] + dx[1]).abs() < 1e-6, "GPU LN translation invariance broken: {dx:?}");
    assert!((dx[0] - 0.088_388_35).abs() < 1e-5, "{dx:?}");

    // 3. Extreme finite magnitudes (`1e20`, `1e-23`, `eps = 0`) and huge constant (`1e38`) stay finite.
    for portable in [false, true] {
        let _g = ForceGuard::set(portable);
        for vals in [vec![1e20f32, -1e20], vec![1e-23f32, -1e-23], vec![1e20, -1e20, 1e20, -1e20]] {
            let len = vals.len();
            let t = Tensor::from_vec(vals, [1, len]).unwrap().to_device(dev).unwrap();
            let y_ln = t.layer_norm(None, None, 0.0).unwrap().to_vec::<f32>().unwrap();
            let y_rms = t.rms_norm(None, 0.0).unwrap().to_vec::<f32>().unwrap();
            for (i, (&a, &b)) in y_ln.iter().zip(&y_rms).enumerate() {
                let want = if i % 2 == 0 { 1.0 } else { -1.0 };
                assert!((a - want).abs() < 1e-5, "portable={portable} ln[{i}]={a} want={want}");
                assert!((b - want).abs() < 1e-5, "portable={portable} rms[{i}]={b} want={want}");
            }
        }
        // 1e38 finite sum overflow guard in LayerNorm mean: constant rows and mixed-sign rows
        // (where separate partial sums overflow to +Inf and -Inf and would cancel to NaN).
        for val in [1e37f32, 1e38f32, -1e38f32] {
            let huge = Tensor::from_vec(vec![val; 8], [1, 8]).unwrap().to_device(dev).unwrap();
            let yh = huge.layer_norm(None, None, 1e-5).unwrap().to_vec::<f32>().unwrap();
            assert!(
                yh.iter().all(|&v| v.is_finite() && v.abs() < 1e-5),
                "portable={portable} val={val:e} huge const LN: {yh:?}"
            );
        }
        let mixed_cases: &[(&[f32], &str)] = &[
            (&[1e38, 1e38, 1e38, 1e38, -1e38, -1e38, -1e38, -1e38], "8x +-1e38"),
            (&[2e38, 2e38, -2e38, -2e38], "4x +-2e38"),
            (&[1.5e38, 1.5e38, 1.5e38, -1.5e38, -1.5e38, -1.5e38], "6x scalar +-1.5e38"),
        ];
        for &(vals, label) in mixed_cases {
            let cpu = Tensor::from_slice(vals, [1, vals.len()]).unwrap();
            let want = cpu.layer_norm(None, None, 0.0).unwrap();
            let got = cpu.to_device(dev).unwrap().layer_norm(None, None, 0.0).unwrap();
            assert_close_t(&got, &want, 1e-5, 1e-5, &format!("mixed huge LN {label} portable={portable}"));
        }
        let uncached_mixed: Vec<f32> = (0..4100).map(|i| if i < 2050 { 1e37 } else { -1e37 }).collect();
        let cpu = Tensor::from_vec(uncached_mixed, [1, 4100]).unwrap();
        let want = cpu.layer_norm(None, None, 0.0).unwrap();
        let got = cpu.to_device(dev).unwrap().layer_norm(None, None, 0.0).unwrap();
        assert_close_t(&got, &want, 1e-5, 1e-5, &format!("uncached mixed huge LN portable={portable}"));
    }

    // 4. NaN and +Inf propagation match CPU.
    let special =
        Tensor::from_slice(&[1.0f32, f32::NAN, 2.0, 3.0, f32::INFINITY, 1.0, 2.0, 3.0], [2, 4]).unwrap();
    let ln_c = special.layer_norm(None, None, 1e-5).unwrap();
    let ln_g = special.to_device(dev).unwrap().layer_norm(None, None, 1e-5).unwrap();
    assert_close_t(&ln_g, &ln_c, 0.0, 0.0, "layer_norm NaN/Inf");
    let rms_c = special.rms_norm(None, 1e-5).unwrap();
    let rms_g = special.to_device(dev).unwrap().rms_norm(None, 1e-5).unwrap();
    assert_close_t(&rms_g, &rms_c, 0.0, 0.0, "rms_norm NaN/Inf");
}

#[test]
fn softmax_backward_fused_paths_match_cpu() {
    let dev = dev!();
    let cases: &[(&[usize], usize, &str)] = &[
        (&[3, 1], 1, "row d=1"),
        (&[4, 3], 1, "row scalar d=3"),
        (&[4, 16], 1, "row vec4 cached d=16"),
        (&[2, 768], 1, "row vec4 cached d=768"),
        (&[2, 1025], 1, "row scalar uncached d=1025"),
        (&[2, 4100], 1, "row vec4 uncached d=4100"),
        (&[2, 16, 48], 1, "col vec4 d=16 inner=48"),
        (&[2, 16, 17], 1, "col scalar d=16 inner=17"),
        (&[2, 64, 12], 1, "col vec4 d=64 inner=12"),
        (&[2, 5, 7], 0, "col dim0 scalar"),
    ];
    for (i, &(shape, dim, label)) in cases.iter().enumerate() {
        let x = randn(shape, 500 + i as u64);
        for portable in [false, true] {
            let _g = ForceGuard::set(portable);
            for log in [false, true] {
                let f = move |v: &[Tensor]| if log { v[0].log_softmax(dim) } else { v[0].softmax(dim) };
                check(
                    dev,
                    std::slice::from_ref(&x),
                    1e-5,
                    1e-4,
                    &format!("sm_bwd {label} log={log} portable={portable}"),
                    f,
                );
            }
        }
    }

    // F16 softmax_backward kernel parity (row + col, vec4 + scalar, softmax + log_softmax).
    if folo_core::backend::computes_f16(dev) {
        let ctx = crate::GpuContext::shared().unwrap();
        for &(dims, label) in &[
            ((3usize, 16usize, 1usize), "f16 row vec4"),
            ((3, 13, 1), "f16 row scalar"),
            ((2, 16, 12), "f16 col vec4"),
            ((2, 16, 9), "f16 col scalar"),
        ] {
            let (o, d, inn) = dims;
            let n = o * d * inn;
            let x = randn(&[o, d, inn], 600 + n as u64)
                .to_dtype(DType::F16)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap();
            let g = randn(&[o, d, inn], 601 + n as u64)
                .to_dtype(DType::F16)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap();
            for log in [false, true] {
                let xl = x.detach().requires_grad_();
                let y = if log { xl.log_softmax(1).unwrap() } else { xl.softmax(1).unwrap() };
                let y_f16_vals = y.to_dtype(DType::F16).unwrap().to_dtype(DType::F32).unwrap();
                let ref_dx = if log {
                    g.sub(&y_f16_vals.exp().unwrap().mul(&g.sum(1, true).unwrap()).unwrap()).unwrap()
                } else {
                    y_f16_vals
                        .mul(&g.sub(&g.mul(&y_f16_vals).unwrap().sum(1, true).unwrap()).unwrap())
                        .unwrap()
                };
                let to_h = |t: &Tensor| -> Vec<half::f16> {
                    t.to_vec::<f32>().unwrap().into_iter().map(half::f16::from_f32).collect()
                };
                let gy = crate::GpuTensor::from_f16(&ctx, &to_h(&y_f16_vals), &[n]).unwrap();
                let gg = crate::GpuTensor::from_f16(&ctx, &to_h(&g), &[n]).unwrap();
                let gdx = crate::GpuTensor::empty(&ctx, &[n], crate::DType::F16).unwrap();
                crate::kernels::softmax_bwd::softmax_backward_dim(
                    &ctx,
                    gy.raw(),
                    gg.raw(),
                    gdx.raw(),
                    dims,
                    log,
                    crate::DType::F16,
                )
                .unwrap();
                let got = Tensor::from_vec(gdx.to_vec().unwrap(), [o, d, inn]).unwrap();
                assert_close_t(&got, &ref_dx, 5e-3, 5e-3, &format!("{label} log={log}"));
            }
        }
    }

    let ctx = crate::GpuContext::shared().unwrap();
    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}

#[test]
fn norm_and_softmax_backward_backend_validation() {
    use folo_core::backend::{Backend, View};
    use folo_core::{Device, Layout, Shape};

    let Some(ctx) = crate::tests::ctx() else {
        return;
    };
    let backend = crate::GpuBackend::new(ctx.clone(), Device::Gpu(0));
    let f32_s = backend.full(Device::Gpu(0), DType::F32, 8, 1.0).unwrap();
    let u32_s = backend.full(Device::Gpu(0), DType::U32, 8, 1.0).unwrap();
    let l2x4 = Layout::contiguous(Shape::from([2, 4]));
    let l2x3 = Layout::contiguous(Shape::from([2, 3]));
    let l_oob = Layout::new(Shape::from([2, 4]), vec![4, 1].into(), 4);
    let x = View::new(&f32_s, &l2x4);
    let x_u32 = View::new(&u32_s, &l2x4);
    let x_bad_shape = View::new(&f32_s, &l2x3);
    let x_oob = View::new(&f32_s, &l_oob);

    // Invalid eps rejected on both forward ops.
    for bad_eps in [-1e-5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(backend.layer_norm(x, None, None, bad_eps).is_err(), "LN eps={bad_eps}");
        assert!(backend.rms_norm(x, None, bad_eps).is_err(), "RMS eps={bad_eps}");
    }
    // Integer dtype rejected on norm and softmax_backward.
    assert!(backend.layer_norm(x_u32, None, None, 1e-5).is_err());
    assert!(backend.rms_norm(x_u32, None, 1e-5).is_err());
    assert!(backend.softmax_backward(x_u32, x_u32, 1, false).is_err());
    // Out-of-bounds view rejected by check_fits.
    assert!(backend.layer_norm(x_oob, None, None, 1e-5).is_err());
    assert!(backend.rms_norm(x_oob, None, 1e-5).is_err());
    assert!(backend.softmax_backward(x_oob, x, 1, false).is_err());
    assert!(backend.softmax_backward(x, x_oob, 1, false).is_err());
    // softmax_backward rejects invalid dim, shape mismatch, and dtype mismatch.
    assert!(backend.softmax_backward(x, x, 2, false).is_err());
    assert!(backend.softmax_backward(x, x_bad_shape, 1, false).is_err());
    assert!(backend.softmax_backward(x, x_u32, 1, false).is_err());
}

#[test]
fn rms_and_layer_norm_f16_and_extreme_backward_match_cpu() {
    use crate::kernels::FORCE_NO_SUBGROUPS;
    use crate::kernels::layer_norm::{
        layer_norm_backward_dtype, layer_norm_forward_dtype, rms_norm_backward_dtype, rms_norm_forward_dtype,
    };
    use crate::tests::{Rng, assert_close, f16_round, to_f16};
    use crate::{DType as GpuDType, GpuTensor};

    struct ForceGuard(bool);
    impl ForceGuard {
        fn set(v: bool) -> Self {
            Self(FORCE_NO_SUBGROUPS.replace(v))
        }
    }
    impl Drop for ForceGuard {
        fn drop(&mut self) {
            FORCE_NO_SUBGROUPS.set(self.0);
        }
    }

    let Some(ctx) = crate::tests::ctx() else {
        return;
    };
    let mut rng = Rng::new(0x58e0_0002);

    // 1. Extreme-scale RMSNorm backward stability (`1e20`, `1e-23`, and `1e35` where `rstd < 1e-30`).
    for portable in [false, true] {
        let _fg = ForceGuard::set(portable);
        for vals in
            [[1e20f32, -1e20, 1e20, -1e20], [1e-23, -1e-23, 1e-23, -1e-23], [1e35, -1e35, 1e35, -1e35]]
        {
            let g_vals = [1.0f32, 2.0, -1.0, 0.5];
            let gx = GpuTensor::from_slice(&ctx, &vals, &[4]).unwrap();
            let gg = GpuTensor::from_slice(&ctx, &g_vals, &[4]).unwrap();
            let gy = GpuTensor::empty(&ctx, &[4], GpuDType::F32).unwrap();
            let grs = GpuTensor::empty(&ctx, &[1], GpuDType::F32).unwrap();
            let gdx = GpuTensor::empty(&ctx, &[4], GpuDType::F32).unwrap();
            let gdw = GpuTensor::empty(&ctx, &[4], GpuDType::F32).unwrap();
            rms_norm_forward_dtype(&ctx, gx.raw(), None, gy.raw(), grs.raw(), 1, 4, 0.0, GpuDType::F32)
                .unwrap();
            rms_norm_backward_dtype(
                &ctx,
                gx.raw(),
                gg.raw(),
                None,
                grs.raw(),
                gdx.raw(),
                Some(gdw.raw()),
                1,
                4,
                GpuDType::F32,
            )
            .unwrap();
            let got_dx = gdx.to_vec().unwrap();
            let got_dw = gdw.to_vec().unwrap();
            assert!(got_dx.iter().all(|v| v.is_finite()), "rms ext dx non-finite: {got_dx:?}");
            assert!(got_dw.iter().all(|v| v.is_finite()), "rms ext dw non-finite: {got_dw:?}");
            assert_close(&got_dw, &[1.0, -2.0, -1.0, -0.5], 1e-5, 1e-5, &format!("rms ext dw p={portable}"));
        }
    }

    // 2. F16 RMSNorm and LayerNorm forward + backward parity (vec4 cached, odd scalar, split-K outer=300).
    if ctx.caps().shader_f16 {
        for &(outer, d, label) in
            &[(6usize, 32usize, "f16 vec4"), (5, 17, "f16 scalar"), (300, 16, "f16 split-k")]
        {
            let total = outer * d;
            let x = f16_round(&rng.vec(total, -1.5, 1.5));
            let grad = f16_round(&rng.vec(total, -1.0, 1.0));
            let w = rng.vec(d, 0.5, 1.5);
            let b = rng.vec(d, -0.5, 0.5);
            let eps = 1e-4f32;

            let mut y_rms = vec![0.0f32; total];
            let mut dx_rms = vec![0.0f32; total];
            let mut dw_rms = vec![0.0f64; d];
            let mut y_ln = vec![0.0f32; total];
            let mut dx_ln = vec![0.0f32; total];
            let mut dw_ln = vec![0.0f64; d];
            let mut db_ln = vec![0.0f64; d];
            for o in 0..outer {
                let row = &x[o * d..(o + 1) * d];
                let gr = &grad[o * d..(o + 1) * d];
                let ms = row.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / d as f64;
                let rstd_r = 1.0 / (ms + eps as f64).sqrt();
                let mut c_r = 0.0f64;
                for i in 0..d {
                    let xh = row[i] as f64 * rstd_r;
                    y_rms[o * d + i] = (xh * w[i] as f64) as f32;
                    let gw = gr[i] as f64 * w[i] as f64;
                    c_r += gw * xh;
                    dw_rms[i] += gr[i] as f64 * xh;
                }
                c_r /= d as f64;
                for i in 0..d {
                    let xh = row[i] as f64 * rstd_r;
                    let gw = gr[i] as f64 * w[i] as f64;
                    dx_rms[o * d + i] = (rstd_r * (gw - xh * c_r)) as f32;
                }

                let mu = row.iter().map(|&v| v as f64).sum::<f64>() / d as f64;
                let var = row.iter().map(|&v| (v as f64 - mu).powi(2)).sum::<f64>() / d as f64;
                let rstd_l = 1.0 / (var + eps as f64).sqrt();
                let (mut s1, mut s2) = (0.0f64, 0.0f64);
                for i in 0..d {
                    let xh = (row[i] as f64 - mu) * rstd_l;
                    y_ln[o * d + i] = (xh * w[i] as f64 + b[i] as f64) as f32;
                    let gw = gr[i] as f64 * w[i] as f64;
                    s1 += gw;
                    s2 += gw * xh;
                    dw_ln[i] += gr[i] as f64 * xh;
                    db_ln[i] += gr[i] as f64;
                }
                for i in 0..d {
                    let xh = (row[i] as f64 - mu) * rstd_l;
                    let gw = gr[i] as f64 * w[i] as f64;
                    dx_ln[o * d + i] = (rstd_l * (gw - s1 / d as f64 - xh * (s2 / d as f64))) as f32;
                }
            }
            let dw_rms: Vec<f32> = dw_rms.into_iter().map(|v| v as f32).collect();
            let dw_ln: Vec<f32> = dw_ln.into_iter().map(|v| v as f32).collect();
            let db_ln: Vec<f32> = db_ln.into_iter().map(|v| v as f32).collect();

            let gx = GpuTensor::from_f16(&ctx, &to_f16(&x), &[total]).unwrap();
            let gg = GpuTensor::from_f16(&ctx, &to_f16(&grad), &[total]).unwrap();
            let gw = GpuTensor::from_slice(&ctx, &w, &[d]).unwrap();
            let gb = GpuTensor::from_slice(&ctx, &b, &[d]).unwrap();
            let gy = GpuTensor::empty(&ctx, &[total], GpuDType::F16).unwrap();
            let gm = GpuTensor::empty(&ctx, &[outer], GpuDType::F32).unwrap();
            let grs = GpuTensor::empty(&ctx, &[outer], GpuDType::F32).unwrap();
            let gdx = GpuTensor::empty(&ctx, &[total], GpuDType::F16).unwrap();
            let gdw = GpuTensor::empty(&ctx, &[d], GpuDType::F32).unwrap();
            let gdb = GpuTensor::empty(&ctx, &[d], GpuDType::F32).unwrap();

            for portable in [false, true] {
                let _fg = ForceGuard::set(portable);
                rms_norm_forward_dtype(
                    &ctx,
                    gx.raw(),
                    Some(gw.raw()),
                    gy.raw(),
                    grs.raw(),
                    outer,
                    d,
                    eps,
                    GpuDType::F16,
                )
                .unwrap();
                rms_norm_backward_dtype(
                    &ctx,
                    gx.raw(),
                    gg.raw(),
                    Some(gw.raw()),
                    grs.raw(),
                    gdx.raw(),
                    Some(gdw.raw()),
                    outer,
                    d,
                    GpuDType::F16,
                )
                .unwrap();
                let dw_tol = if outer >= 256 { 3e-2 } else { 8e-3 };
                assert_close(
                    &gy.to_vec().unwrap(),
                    &y_rms,
                    6e-3,
                    5e-3,
                    &format!("rms {label} y p={portable}"),
                );
                assert_close(
                    &gdx.to_vec().unwrap(),
                    &dx_rms,
                    8e-3,
                    6e-3,
                    &format!("rms {label} dx p={portable}"),
                );
                assert_close(
                    &gdw.to_vec().unwrap(),
                    &dw_rms,
                    dw_tol,
                    5e-3,
                    &format!("rms {label} dw p={portable}"),
                );

                layer_norm_forward_dtype(
                    &ctx,
                    gx.raw(),
                    Some(gw.raw()),
                    Some(gb.raw()),
                    gy.raw(),
                    gm.raw(),
                    grs.raw(),
                    outer,
                    d,
                    eps,
                    GpuDType::F16,
                )
                .unwrap();
                layer_norm_backward_dtype(
                    &ctx,
                    gx.raw(),
                    gg.raw(),
                    Some(gw.raw()),
                    gm.raw(),
                    grs.raw(),
                    gdx.raw(),
                    Some(gdw.raw()),
                    Some(gdb.raw()),
                    outer,
                    d,
                    GpuDType::F16,
                )
                .unwrap();
                assert_close(&gy.to_vec().unwrap(), &y_ln, 6e-3, 5e-3, &format!("ln {label} y p={portable}"));
                assert_close(
                    &gdx.to_vec().unwrap(),
                    &dx_ln,
                    8e-3,
                    6e-3,
                    &format!("ln {label} dx p={portable}"),
                );
                assert_close(
                    &gdw.to_vec().unwrap(),
                    &dw_ln,
                    dw_tol,
                    5e-3,
                    &format!("ln {label} dw p={portable}"),
                );
                assert_close(
                    &gdb.to_vec().unwrap(),
                    &db_ln,
                    dw_tol,
                    5e-3,
                    &format!("ln {label} db p={portable}"),
                );
            }
        }
    }
    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}

#[test]
fn layer_norm_and_rms_norm_f16_amp_mixed_and_uniform() {
    let dev = dev!();
    if !folo_core::backend::computes_f16(dev) {
        eprintln!("note: skipping f16 norm AMP test, adapter has no shader-f16");
        return;
    }

    // 1. Mixed AMP: x: F16 with F32 master weight & bias, plus scaled F16 upstream grad > f16::MAX (65504).
    let x_q = randn(&[16, 12], 810).to_dtype(DType::F16).unwrap().to_dtype(DType::F32).unwrap();
    let w_f32 = randn(&[12], 811).add_scalar(1.0).unwrap();
    let b_f32 = randn(&[12], 812);
    // Upstream grad 8192 across 16 rows -> dbias = 131_072 (> 65504) which would overflow F16!
    let g_up_f32 = Tensor::full([16, 12], 8192.0f32).to_device(dev).unwrap();
    let g_up_f16 = g_up_f32.to_dtype(DType::F16).unwrap();

    // LayerNorm: F16 x + F32 w/b vs F32 reference.
    let x16 = x_q.to_device(dev).unwrap().to_dtype(DType::F16).unwrap().detach().requires_grad_();
    let w32 = w_f32.to_device(dev).unwrap().detach().requires_grad_();
    let b32 = b_f32.to_device(dev).unwrap().detach().requires_grad_();
    let y16 = x16.layer_norm(Some(&w32), Some(&b32), 1e-5).unwrap();
    assert_eq!(y16.dtype(), DType::F16);

    let x32 = x_q.to_device(dev).unwrap().detach().requires_grad_();
    let w32_ref = w_f32.to_device(dev).unwrap().detach().requires_grad_();
    let b32_ref = b_f32.to_device(dev).unwrap().detach().requires_grad_();
    let y32 = x32.layer_norm(Some(&w32_ref), Some(&b32_ref), 1e-5).unwrap();
    assert_close_t(&y16.to_dtype(DType::F32).unwrap(), &y32, 3e-3, 3e-3, "ln mixed f16 y");

    let g16 = y16.backward_with(&g_up_f16).unwrap();
    let g32 = y32.backward_with(&g_up_f32).unwrap();
    let (dx16, dw16, db16) = (g16.get(&x16).unwrap(), g16.get(&w32).unwrap(), g16.get(&b32).unwrap());
    assert_eq!((dx16.dtype(), dw16.dtype(), db16.dtype()), (DType::F16, DType::F32, DType::F32));
    assert!(dw16.to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));
    assert!(db16.to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));
    assert_close_t(dw16, g32.get(&w32_ref).unwrap(), 1e-2, 1e-4, "ln mixed f16 dw");
    assert_close_t(db16, g32.get(&b32_ref).unwrap(), 1e-1, 1e-5, "ln mixed f16 db");
    for v in db16.to_vec::<f32>().unwrap() {
        assert!((v - 131_072.0).abs() < 1e-1, "ln mixed db expected 131072.0, got {v}");
    }
    assert_close_t(
        &dx16.to_dtype(DType::F32).unwrap(),
        g32.get(&x32).unwrap(),
        10.0,
        2e-3,
        "ln mixed f16 dx",
    );

    // RMSNorm: F16 x + F32 w vs F32 reference with scaled grad > 65504.
    let xr16 = x_q.to_device(dev).unwrap().to_dtype(DType::F16).unwrap().detach().requires_grad_();
    let wr32 = w_f32.to_device(dev).unwrap().detach().requires_grad_();
    let yr16 = xr16.rms_norm(Some(&wr32), 1e-5).unwrap();
    assert_eq!(yr16.dtype(), DType::F16);

    let xr32 = x_q.to_device(dev).unwrap().detach().requires_grad_();
    let wr32_ref = w_f32.to_device(dev).unwrap().detach().requires_grad_();
    let yr32 = xr32.rms_norm(Some(&wr32_ref), 1e-5).unwrap();
    assert_close_t(&yr16.to_dtype(DType::F32).unwrap(), &yr32, 3e-3, 3e-3, "rms mixed f16 y");

    // Use positive x for RMSNorm so dw = sum(g * x_hat) > 65504 as well!
    let xp_q = x_q
        .abs()
        .unwrap()
        .add_scalar(0.5)
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap();
    let xpr16 = xp_q.to_device(dev).unwrap().to_dtype(DType::F16).unwrap().detach().requires_grad_();
    let wpr32 = w_f32.to_device(dev).unwrap().detach().requires_grad_();
    let ypr16 = xpr16.rms_norm(Some(&wpr32), 1e-5).unwrap();
    let xpr32 = xp_q.to_device(dev).unwrap().detach().requires_grad_();
    let wpr32_ref = w_f32.to_device(dev).unwrap().detach().requires_grad_();
    let ypr32 = xpr32.rms_norm(Some(&wpr32_ref), 1e-5).unwrap();
    let gr16 = ypr16.backward_with(&g_up_f16).unwrap();
    let gr32 = ypr32.backward_with(&g_up_f32).unwrap();
    let (dxr16, dwr16) = (gr16.get(&xpr16).unwrap(), gr16.get(&wpr32).unwrap());
    assert_eq!((dxr16.dtype(), dwr16.dtype()), (DType::F16, DType::F32));
    let dwr_vals = dwr16.to_vec::<f32>().unwrap();
    assert!(dwr_vals.iter().all(|v| v.is_finite() && *v > 65_504.0), "expected F32 dw > 65504: {dwr_vals:?}");
    assert_close_t(dwr16, gr32.get(&wpr32_ref).unwrap(), 1e-1, 1e-4, "rms mixed f16 dw");
    assert_close_t(
        &dxr16.to_dtype(DType::F32).unwrap(),
        gr32.get(&xpr32).unwrap(),
        10.0,
        2e-3,
        "rms mixed f16 dx",
    );

    // 2. All-F16 LayerNorm and RMSNorm forward + backward.
    let g_small_f32 = randn(&[16, 12], 813)
        .to_dtype(DType::F16)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .to_device(dev)
        .unwrap();
    let g_small_f16 = g_small_f32.to_dtype(DType::F16).unwrap();
    let xa16 = x_q.to_device(dev).unwrap().to_dtype(DType::F16).unwrap().detach().requires_grad_();
    let wa16 = w_f32.to_device(dev).unwrap().to_dtype(DType::F16).unwrap().detach().requires_grad_();
    let ba16 = b_f32.to_device(dev).unwrap().to_dtype(DType::F16).unwrap().detach().requires_grad_();
    let ya_ln = xa16.layer_norm(Some(&wa16), Some(&ba16), 1e-5).unwrap();
    let ga_ln = ya_ln.backward_with(&g_small_f16).unwrap();
    assert_eq!(
        (
            ga_ln.get(&xa16).unwrap().dtype(),
            ga_ln.get(&wa16).unwrap().dtype(),
            ga_ln.get(&ba16).unwrap().dtype()
        ),
        (DType::F16, DType::F16, DType::F16)
    );
    let ya_rms = xa16.rms_norm(Some(&wa16), 1e-5).unwrap();
    let ga_rms = ya_rms.backward_with(&g_small_f16).unwrap();
    assert_eq!(
        (ga_rms.get(&xa16).unwrap().dtype(), ga_rms.get(&wa16).unwrap().dtype()),
        (DType::F16, DType::F16)
    );

    // 3. F32 input still rejects F16 parameters.
    assert!(matches!(x32.layer_norm(Some(&wa16), None, 1e-5), Err(folo_core::Error::DTypeMismatch { .. })));
    assert!(matches!(x32.rms_norm(Some(&wa16), 1e-5), Err(folo_core::Error::DTypeMismatch { .. })));
}
