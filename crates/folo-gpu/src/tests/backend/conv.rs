//! Conv2d forward and gradients, split-K, strides beyond the kernel and batches beyond one dispatch.

use folo_core::{DType, Device, Tensor};

use super::fixtures::{assert_close_t, check, check_f16_fwd_bwd, dev, f16_round, force_no_subgroups, randn};

#[test]
fn conv2d_forward_and_backward() {
    let dev = dev!();
    // (x, w, stride, padding, dilation, groups, bias)
    let cases = [
        ([2, 5, 9, 11], [7, 5, 3, 3], 1, 1, 1, 1, true),
        ([2, 6, 13, 10], [8, 6, 3, 3], 2, 1, 1, 1, false),
        ([1, 8, 12, 12], [16, 8, 1, 1], 1, 0, 1, 1, true),
        ([2, 3, 17, 17], [5, 3, 1, 1], 2, 0, 1, 1, false),
        ([1, 4, 15, 14], [6, 4, 5, 5], 1, 4, 2, 1, true),
        ([2, 8, 9, 9], [12, 4, 3, 3], 1, 1, 1, 2, true),
        ([2, 6, 11, 11], [6, 1, 3, 3], 1, 1, 1, 6, true),
        ([1, 4, 12, 13], [8, 1, 5, 5], 2, 2, 1, 4, false),
        ([1, 3, 32, 32], [16, 3, 3, 3], 2, 1, 1, 1, true),
        // Stride phases (input gradient decomposition).
        ([2, 8, 11, 9], [12, 4, 3, 3], 2, 1, 1, 2, false),
        ([2, 5, 13, 12], [7, 5, 3, 3], 2, 0, 1, 1, false),
        ([1, 6, 14, 13], [9, 6, 2, 2], 3, 1, 1, 1, false),
        ([2, 4, 12, 15], [8, 4, 4, 4], 2, 1, 1, 1, false),
        ([1, 4, 15, 15], [6, 4, 3, 3], 2, 2, 2, 1, false),
        // Weight-gradient tiles picked by shape (`conv::pick_config_weight_grad`).
        ([2, 16, 20, 19], [24, 16, 3, 3], 1, 1, 1, 1, true),
        ([2, 16, 12, 12], [128, 16, 3, 3], 1, 1, 1, 1, false),
        ([1, 20, 10, 11], [70, 20, 3, 3], 2, 1, 1, 1, false),
    ];
    for (i, &(xs, ws, s, p, d, g, has_bias)) in cases.iter().enumerate() {
        let x = randn(&xs, 30 + i as u64);
        let w = randn(&ws, 40 + i as u64).mul_scalar(0.3).unwrap();
        let b = randn(&[ws[0]], 50 + i as u64);
        let atol = 1e-4 * ((ws[1] * ws[2] * ws[3]) as f32).sqrt();
        check(dev, &[x, w, b], atol, 1e-4, &format!("conv2d case {i}"), move |v| {
            v[0].conv2d(&v[1], if has_bias { Some(&v[2]) } else { None }, s, p, d, g)
        });
    }
}

#[test]
fn conv2d_weight_gradient_split_k() {
    let dev = dev!();
    let x = randn(&[2, 3, 96, 96], 60);
    let w = randn(&[4, 3, 3, 3], 61).mul_scalar(0.3).unwrap();
    check(dev, &[x, w], 2e-3, 1e-4, "split-k weight gradient", |v| v[0].conv2d(&v[1], None, 1, 1, 1, 1));
    let dw = randn(&[4, 1, 3, 3], 62);
    let xd = randn(&[2, 4, 80, 80], 63);
    check(dev, &[xd, dw], 2e-3, 1e-4, "depthwise weight gradient chunks", |v| {
        v[0].conv2d(&v[1], None, 1, 1, 1, 4)
    });
}

#[test]
fn conv2d_input_gradient_stride_beyond_kernel() {
    let dev = dev!();
    let ones = |shape: &[usize]| Tensor::ones(shape);
    check(dev, &[ones(&[1, 2, 4, 4]), ones(&[3, 2, 1, 1])], 1e-5, 0.0, "stride 65536", |v| {
        v[0].conv2d(&v[1], None, 65536, 0, 1, 1)
    });
    let x = ones(&[1, 2, 4, 4]).to_device(dev).unwrap().requires_grad_();
    let w = ones(&[3, 2, 1, 1]).to_device(dev).unwrap();
    let y = x.conv2d(&w, None, 65536, 0, 1, 1).unwrap();
    assert_eq!(y.dims(), &[1, 3, 1, 1]);
    let gx = y.sum_all().unwrap().backward().unwrap().get(&x).unwrap().to_vec::<f32>().unwrap();
    let want: Vec<f32> = (0..32).map(|i| if i % 16 == 0 { 3.0 } else { 0.0 }).collect();
    assert_eq!(gx, want, "stride 65536 input gradient");
    for (i, (xs, ws, s, p)) in [
        ([2, 3, 17, 19], [4, 3, 1, 1], 4, 0),
        ([1, 4, 23, 21], [5, 4, 3, 3], 5, 1),
        ([1, 2, 9, 9], [3, 2, 2, 2], 7, 3),
    ]
    .into_iter()
    .enumerate()
    {
        let x = randn(&xs, 70 + i as u64);
        let w = randn(&ws, 80 + i as u64).mul_scalar(0.3).unwrap();
        let atol = 1e-4 * ((ws[1] * ws[2] * ws[3]) as f32).sqrt();
        check(dev, &[x, w], atol, 1e-4, &format!("kernel {} stride {s}", ws[2]), move |v| {
            v[0].conv2d(&v[1], None, s, p, 1, 1)
        });
    }
}

#[test]
fn conv2d_batches_beyond_one_dispatch() {
    let dev = dev!();
    for (i, (xs, ws, s, p, g)) in [
        ([70000, 1, 3, 3], [2, 1, 3, 3], 1, 1, 1),
        ([70000, 2, 4, 4], [2, 2, 3, 3], 2, 1, 1),
        ([40000, 4, 2, 2], [4, 2, 1, 1], 1, 0, 2),
        ([70000, 2, 3, 3], [2, 1, 3, 3], 1, 1, 2),
    ]
    .into_iter()
    .enumerate()
    {
        let x = randn(&xs, 110 + i as u64);
        let w = randn(&ws, 120 + i as u64).mul_scalar(0.3).unwrap();
        let b = randn(&[ws[0]], 130 + i as u64);
        check(dev, &[x, w, b], 2e-3, 1e-4, &format!("conv {xs:?} {ws:?} s{s} g{g}"), move |v| {
            v[0].conv2d(&v[1], Some(&v[2]), s, p, 1, g)
        });
    }
    if folo_core::backend::computes_f16(dev) {
        let x = randn(&[70001, 1, 3, 3], 140).to_dtype(DType::F16).unwrap();
        let w = randn(&[2, 1, 3, 3], 141).mul_scalar(0.3).unwrap().to_dtype(DType::F16).unwrap();
        let y = x.to_device(dev).unwrap().conv2d(&w.to_device(dev).unwrap(), None, 1, 1, 1, 1).unwrap();
        let want = x
            .to_dtype(DType::F32)
            .unwrap()
            .conv2d(&w.to_dtype(DType::F32).unwrap(), None, 1, 1, 1, 1)
            .unwrap();
        assert_close_t(&y.to_dtype(DType::F32).unwrap(), &want, 2e-3, 2e-3, "f16 conv batch 70001");
    }
}

#[test]
fn conv2d_many_groups_run_one_image_at_a_time() {
    let dev = dev!();
    for (i, (xs, ws, g)) in [
        ([3, 65536, 1, 1], [32768, 2, 1, 1], 32768),
        ([3, 32769, 1, 1], [32769, 1, 1, 1], 32769),
        ([3, 65538, 1, 1], [32769, 2, 1, 1], 32769),
        ([3, 32769, 1, 1], [65538, 1, 1, 1], 32769),
    ]
    .into_iter()
    .enumerate()
    {
        let seed = 150 + 3 * i as u64;
        let (x, w, gy) = (
            f16_round(&randn(&xs, seed)),
            f16_round(&randn(&ws, seed + 1)),
            f16_round(&randn(&[3, ws[0], 1, 1], seed + 2)),
        );
        let run = |d: Device, amp: bool| {
            let xl = x.to_device(d).unwrap().detach().requires_grad_();
            let y = {
                let _a = amp.then(folo_core::autocast);
                xl.conv2d(&w.to_device(d).unwrap(), None, 1, 0, 1, g)
                    .unwrap_or_else(|e| panic!("conv {xs:?} {ws:?} on {d:?} amp {amp}: {e}"))
            };
            assert_eq!(y.dtype(), if amp { DType::F16 } else { DType::F32 });
            let gr = y.backward_with(&gy.to_device(d).unwrap().to_dtype(y.dtype()).unwrap()).unwrap();
            (y.to_dtype(DType::F32).unwrap(), gr.get(&xl).unwrap().clone())
        };
        let (yc, gc) = run(Device::Cpu, false);
        let mut runs = vec![(false, 1e-5)];
        if folo_core::backend::computes_f16(dev) {
            runs.push((true, 2e-3));
        }
        for (amp, tol) in runs {
            let (yg, gg) = run(dev, amp);
            let what = format!("conv {xs:?} {ws:?} g{g} amp {amp}");
            assert_close_t(&yg, &yc, tol, tol, &what);
            assert_close_t(&gg, &gc, tol, tol, &format!("{what}: input gradient"));
        }
    }
}

#[test]
fn depthwise_grad_vx4_and_subgroup_vec4_parity() {
    let dev = dev!();
    let has_f16 = folo_core::backend::computes_f16(dev);

    let cases = [
        ([2, 8, 9, 16], [8, 1, 3, 3], 1, 1, 1, 8),
        ([2, 6, 7, 5], [6, 1, 3, 3], 1, 1, 1, 6),
        ([1, 4, 3, 1], [4, 1, 3, 3], 1, 1, 1, 4),
        ([1, 4, 4, 2], [4, 1, 3, 3], 1, 1, 1, 4),
        ([1, 4, 4, 3], [4, 1, 3, 3], 1, 1, 1, 4),
        ([2, 4, 12, 20], [4, 1, 5, 5], 1, 2, 1, 4),
        ([2, 3, 10, 12], [3, 1, 7, 7], 1, 3, 1, 3),
        ([2, 4, 8, 8], [8, 1, 3, 3], 1, 1, 1, 4),
        ([2, 4, 8, 8], [4, 1, 1, 1], 1, 0, 1, 4),
        ([2, 4, 11, 16], [4, 1, 3, 3], 2, 1, 1, 4),
        ([2, 4, 9, 12], [4, 1, 3, 3], 1, 2, 2, 4),
        ([2, 2, 41, 64], [2, 1, 3, 3], 1, 1, 1, 2),
    ];

    for (idx, &(xs, ws, s, p, dil, g)) in cases.iter().enumerate() {
        let seed = 200 + idx as u64 * 4;
        let x = randn(&xs, seed);
        let w = randn(&ws, seed + 1).mul_scalar(0.3).unwrap();
        for force_portable in [false, true] {
            let _guard = force_no_subgroups(force_portable);
            let label = format!("dw {xs:?} {ws:?} s{s} p{p} d{dil} g{g} portable={force_portable}");
            check(dev, &[x.clone(), w.clone()], 5e-4, 2e-4, &format!("f32 {label}"), move |v| {
                v[0].conv2d(&v[1], None, s, p, dil, g)
            });
            if has_f16 {
                check_f16_fwd_bwd(
                    dev,
                    &[x.clone(), w.clone()],
                    seed + 2,
                    None,
                    &[3e-3, 5e-3],
                    &format!("f16 {label}"),
                    move |v| v[0].conv2d(&v[1], None, s, p, dil, g),
                );
            }
        }
    }

    // Asymmetric stride (SH=2, SW=1, ow % 4 == 0).
    let params = folo_core::Conv2dParams { stride: [2, 1], padding: [1, 1], dilation: [1, 1], groups: 4 };
    check(
        dev,
        &[randn(&[2, 4, 11, 12], 290), randn(&[4, 1, 3, 3], 291).mul_scalar(0.3).unwrap()],
        5e-4,
        2e-4,
        "dw asymmetric stride [2, 1]",
        move |v| v[0].conv2d_with(&v[1], None, &params),
    );

    // Non-finite border checks: padded terms must not multiply 0.0 * ±inf into NaN in VX4 dX or VEC4 dW.
    let params = folo_core::Conv2dParams { stride: [1, 1], padding: [0, 1], dilation: [1, 1], groups: 2 };
    let xg = Tensor::ones([1, 2, 1, 4]).to_device(dev).unwrap().detach().requires_grad_();
    let wg = Tensor::from_slice(&[0.0f32, 1.0, f32::INFINITY, 0.0, 1.0, f32::INFINITY], [2, 1, 1, 3])
        .unwrap()
        .to_device(dev)
        .unwrap();
    let gy = Tensor::from_slice(&[2.0f32, 3.0, 4.0, 5.0, 2.0, 3.0, 4.0, 5.0], [1, 2, 1, 4]).unwrap();
    let dx = xg
        .conv2d_with(&wg, None, &params)
        .unwrap()
        .backward_with(&gy.to_device(dev).unwrap())
        .unwrap()
        .get(&xg)
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    assert_eq!((dx[0], dx[4]), (2.0, 2.0), "VX4 dX padded border must not turn 0 * inf into NaN: {dx:?}");

    let x2 = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0], [1, 2, 1, 4]).unwrap();
    let wg2 = Tensor::ones([2, 1, 1, 3]).to_device(dev).unwrap().detach().requires_grad_();
    let gy2 = Tensor::from_slice(&[f32::INFINITY, 1.0, 1.0, 1.0, f32::INFINITY, 1.0, 1.0, 1.0], [1, 2, 1, 4])
        .unwrap();
    let dw = x2
        .to_device(dev)
        .unwrap()
        .conv2d_with(&wg2, None, &params)
        .unwrap()
        .backward_with(&gy2.to_device(dev).unwrap())
        .unwrap()
        .get(&wg2)
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    assert_eq!((dw[0], dw[3]), (6.0, 6.0), "VEC4 dW padded border must not turn inf * 0 into NaN: {dw:?}");
}

#[test]
fn depthwise_backward_input_tiled_s2_and_vx4_parity() {
    let dev = dev!();
    let ctx = crate::context_for(dev).unwrap();
    let has_f16 = ctx.caps().shader_f16;

    let cases = [
        ([1, 4, 64, 64], [4, 1, 3, 3], 1, 1, 4, "dw_dx tiled 3x3 even"),
        ([1, 3, 65, 67], [3, 1, 5, 5], 1, 2, 3, "dw_dx tiled 5x5 odd"),
        ([1, 2, 64, 68], [4, 1, 7, 7], 1, 3, 2, "dw_dx tiled 7x7 mult2"),
        ([2, 4, 16, 16], [4, 1, 3, 3], 2, 1, 4, "dw_dx s2 3x3 p1 even"),
        ([2, 3, 15, 17], [3, 1, 3, 3], 2, 1, 3, "dw_dx s2 3x3 p1 odd"),
        ([1, 4, 14, 15], [4, 1, 3, 3], 2, 0, 4, "dw_dx s2 3x3 p0 odd"),
        ([2, 3, 18, 19], [6, 1, 5, 5], 2, 2, 3, "dw_dx s2 5x5 p2 mult2"),
        ([1, 4, 12, 14], [4, 1, 2, 2], 2, 0, 4, "dw_dx s2 2x2 p0"),
        ([2, 4, 12, 16], [4, 1, 3, 3], 1, 1, 4, "dw_dx vx4 vec4_out 3x3"),
        ([2, 4, 10, 12], [4, 1, 1, 1], 1, 0, 4, "dw_dx vx4 vec4_out 1x1"),
        ([2, 3, 9, 11], [6, 1, 5, 5], 1, 2, 3, "dw_dx vx4 scalar_out 5x5 mult2"),
    ];
    for (idx, &(xs, ws, s, p, g, label)) in cases.iter().enumerate() {
        let x = randn(&xs, 600 + idx as u64);
        let w = randn(&ws, 700 + idx as u64).mul_scalar(0.3).unwrap();
        let atol = 2e-4 * ((ws[2] * ws[3]) as f32).sqrt();
        check(dev, &[x.clone(), w.clone()], atol, 1e-4, label, move |v| v[0].conv2d(&v[1], None, s, p, 1, g));
        if has_f16 && xs[2] <= 64 {
            check_f16_fwd_bwd(
                dev,
                &[x, w],
                800 + idx as u64,
                None,
                &[5e-3],
                &format!("f16 {label}"),
                move |v| v[0].conv2d(&v[1].detach(), None, s, p, 1, g),
            );
        }
    }

    // Infinite weight at a padded corner must not turn zero-padded out-of-bounds taps into NaN on TILED or S2.
    for &(h, w_dim, stride) in &[(64usize, 64usize, 1usize), (16, 16, 2)] {
        let mut wv = vec![1.0f32; 18];
        wv[0] = f32::INFINITY;
        wv[9] = f32::INFINITY;
        let xg = Tensor::ones([1, 2, h, w_dim]).to_device(dev).unwrap().detach().requires_grad_();
        let yg = xg
            .conv2d(
                &Tensor::from_vec(wv, [2, 1, 3, 3]).unwrap().to_device(dev).unwrap(),
                None,
                stride,
                1,
                1,
                2,
            )
            .unwrap();
        let gv = yg
            .backward_with(&Tensor::ones(yg.dims()).to_device(dev).unwrap())
            .unwrap()
            .get(&xg)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        let want = if stride == 1 { 4.0f32 } else { 1.0f32 };
        assert_eq!((gv[h * w_dim - 1], gv[2 * h * w_dim - 1]), (want, want), "stride={stride} corner");
    }

    // Stride-2 tap accumulation preserves ascending (ky, kx) order so cancelling extreme weights do not overflow.
    let a = 2.0f32.powi(127);
    let mut wv = vec![0.0f32; 18];
    for ch in 0..2 {
        let b = ch * 9;
        wv[b] = a;
        wv[b + 2] = -a;
        wv[b + 6] = a;
    }
    let xg = Tensor::zeros([1, 2, 5, 5]).to_device(dev).unwrap().detach().requires_grad_();
    let yg = xg
        .conv2d(&Tensor::from_vec(wv, [2, 1, 3, 3]).unwrap().to_device(dev).unwrap(), None, 2, 0, 1, 2)
        .unwrap();
    let gv = yg
        .backward_with(&Tensor::ones(yg.dims()).to_device(dev).unwrap())
        .unwrap()
        .get(&xg)
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    assert_eq!((gv[12], gv[37]), (a, a), "s2 tap order (2,2)");
    assert!(ctx.kernels_without_registry().is_empty());
}
