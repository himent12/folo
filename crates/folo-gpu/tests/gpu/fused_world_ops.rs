//! Parity, edge-case, single-dispatch, and `ForwardPlans` tests for the WebGPU-portable fused
//! `GroupNorm + AdaGN/FiLM + GELU/SiLU` (`adagn_act`) and `QK-RMSNorm + 2D-RoPE` (`qk_rmsnorm_rope2d`)
//! kernels.

use folo_core::rng::Rng;
use folo_core::{DType, Error, NormAct, Tensor, with_no_grad};
use folo_gpu::{AdagnAct, GpuTensor, group_norm_film_act, qk_rmsnorm_rope2d};
use folo_nn::{Forward, Module, RmsNorm, RoPE2d};

use crate::{
    TEST_LOCK, assert_nan_pattern_matches, assert_plan_replays, assert_registered, f32s, private_dev,
    quant_f16, randn, to_dev, trace_ops,
};

fn act_f64(x: f64, act: NormAct) -> f64 {
    match act {
        NormAct::None => x,
        NormAct::Gelu => {
            if x.is_nan() {
                return x;
            }
            if x.abs() >= 10.0 {
                return if x >= 0.0 { x } else { 0.0 };
            }
            let u = 0.7978845608028654_f64 * (x + 0.044715_f64 * x * x * x);
            0.5 * x * (1.0 + u.tanh())
        }
        NormAct::Silu => {
            if x.is_nan() {
                return x;
            }
            let e = (-x.abs()).exp();
            let s = if x >= 0.0 { 1.0 / (1.0 + e) } else { e / (1.0 + e) };
            x * s
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_ref_adagn(
    x: &[f32],
    [b, c, h, w]: [usize; 4],
    groups: usize,
    gamma: Option<&[f32]>,
    beta: Option<&[f32]>,
    scale: Option<&[f32]>,
    shift: Option<&[f32]>,
    eps: f32,
    act: NormAct,
) -> Vec<f32> {
    let hw = h * w;
    let cpg = c / groups;
    let m = (cpg * hw) as f64;
    let mut out = vec![0.0f32; x.len()];
    for n in 0..b {
        for g in 0..groups {
            let mut sum = 0.0f64;
            for cg in 0..cpg {
                let ch = g * cpg + cg;
                let base = (n * c + ch) * hw;
                for i in 0..hw {
                    sum += x[base + i] as f64;
                }
            }
            let mean = sum / m;
            let mut sq = 0.0f64;
            for cg in 0..cpg {
                let ch = g * cpg + cg;
                let base = (n * c + ch) * hw;
                for i in 0..hw {
                    let d = x[base + i] as f64 - mean;
                    sq += d * d;
                }
            }
            let rstd = 1.0 / (sq / m + eps as f64).sqrt();
            for cg in 0..cpg {
                let ch = g * cpg + cg;
                let gc = gamma.map_or(1.0, |v| v[ch] as f64);
                let bc = beta.map_or(0.0, |v| v[ch] as f64);
                let sc = scale.map_or(1.0, |v| 1.0 + v[n * c + ch] as f64);
                let fc = shift.map_or(0.0, |v| v[n * c + ch] as f64);
                let base = (n * c + ch) * hw;
                for i in 0..hw {
                    let z = (x[base + i] as f64 - mean) * rstd;
                    let aff = z * gc + bc;
                    let mod_v = aff * sc + fc;
                    out[base + i] = act_f64(mod_v, act) as f32;
                }
            }
        }
    }
    out
}

fn max_abs_diff(got: &[f32], want: &[f32], label: &str) -> f32 {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    let mut worst = (0usize, 0.0f32, 0.0f32, 0.0f32);
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        assert!(a.is_finite() && b.is_finite(), "{label}[{i}]: non-finite got={a} want={b}");
        let d = (a - b).abs();
        if d > worst.3 {
            worst = (i, a, b, d);
        }
    }
    worst.3
}

fn bounded_f32(shape: &[usize], seed: u64) -> Tensor {
    let n: usize = shape.iter().product();
    let mut rng = Rng::seed(seed);
    let data: Vec<f32> = (0..n).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
    Tensor::from_vec(data, shape).unwrap()
}

#[test]
fn adagn_act_parity_shapes_modes_and_dtypes() {
    let _lock = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 6 {
        return;
    }
    let dtypes: Vec<(DType, f32)> = if ctx.caps().shader_f16 {
        vec![(DType::F32, 1e-5), (DType::F16, 2e-3)]
    } else {
        vec![(DType::F32, 1e-5)]
    };

    // Covers: cached aligned (HW_VEC4), cached cross-channel VEC4 (cpg=4, hw=3), cached scalar (odd),
    // non-aligned spatial dims (5x7, 13x17, 1x1), multiple batch sizes, and streaming (>1024 units:
    // aligned vec4 64x64 and odd scalar 37x31).
    let shapes: &[([usize; 4], usize)] = &[
        ([1, 16, 8, 8], 4),
        ([2, 32, 16, 16], 8),
        ([3, 12, 5, 7], 4),    // scalar odd spatial
        ([2, 16, 1, 3], 4),    // VEC4 cross-channel (cpg=4, hw=3, m=12)
        ([4, 9, 13, 17], 3),   // scalar non-aligned
        ([2, 8, 1, 1], 4),     // 1x1 spatial
        ([1, 64, 64, 64], 8),  // streaming HW_VEC4 (m=32768, units=8192 > 1024)
        ([2, 6, 37, 31], 2),   // streaming scalar (cpg=3, hw=1147, units=3441 > 1024)
        ([1, 8, 33, 33], 2),   // streaming cross-channel VEC4 && !HW_VEC4 (cpg=4, hw=1089, units=1089 > 1024)
        ([1, 192, 12, 40], 8), // World/Omni Nano 320x96 P5 (m=11520, units=2880 > 1024)
    ];

    for (si, &([b, c, h, w], groups)) in shapes.iter().enumerate() {
        let x_f32 = randn(&[b, c, h, w], 100 + si as u64);
        let x_f16_src = bounded_f32(&[b, c, h, w], 150 + si as u64);
        let g_cpu = Tensor::randn([c], 1.0, 0.15, &mut Rng::seed(200 + si as u64));
        let b_cpu = Tensor::randn([c], 0.0, 0.15, &mut Rng::seed(300 + si as u64));
        let pair_cpu = Tensor::randn([b, 2 * c], 0.0, 0.15, &mut Rng::seed(400 + si as u64));
        let fs_cpu = pair_cpu.narrow(1, 0, c).unwrap();
        let fb_cpu = pair_cpu.narrow(1, c, c).unwrap();

        for &(dt, tol) in &dtypes {
            let x_cpu = if dt == DType::F16 { &x_f16_src } else { &x_f32 };
            let x_ref = if dt == DType::F16 { quant_f16(x_cpu) } else { x_cpu.clone() };
            let g_ref = if dt == DType::F16 { quant_f16(&g_cpu) } else { g_cpu.clone() };
            let b_ref = if dt == DType::F16 { quant_f16(&b_cpu) } else { b_cpu.clone() };
            let fs_ref = if dt == DType::F16 { quant_f16(&fs_cpu) } else { fs_cpu.clone() };
            let fb_ref = if dt == DType::F16 { quant_f16(&fb_cpu) } else { fb_cpu.clone() };

            let x_g = to_dev(x_cpu, dev, dt);
            let g_g = to_dev(&g_cpu, dev, dt);
            let b_g = to_dev(&b_cpu, dev, dt);
            // Keep pair_g strided via narrow to exercise zero-copy FiLM row_stride path.
            let pair_g = to_dev(&pair_cpu, dev, dt);
            let fs_g = pair_g.narrow(1, 0, c).unwrap();
            let fb_g = pair_g.narrow(1, c, c).unwrap();

            for &has_film in &[false, true] {
                for act in [NormAct::None, NormAct::Gelu, NormAct::Silu] {
                    // Test every combination on first 4 shapes; keep larger streaming shapes snappy.
                    if si >= 6 && !has_film && act == NormAct::Gelu {
                        continue;
                    }
                    let want = cpu_ref_adagn(
                        &f32s(&x_ref),
                        [b, c, h, w],
                        groups,
                        Some(&f32s(&g_ref)),
                        Some(&f32s(&b_ref)),
                        has_film.then(|| f32s(&fs_ref)).as_deref(),
                        has_film.then(|| f32s(&fb_ref)).as_deref(),
                        1e-5,
                        act,
                    );
                    let (got_t, ops) = trace_ops(&ctx, || {
                        with_no_grad(|| {
                            group_norm_film_act(
                                &x_g,
                                groups,
                                Some(&g_g),
                                Some(&b_g),
                                has_film.then_some(&fs_g),
                                has_film.then_some(&fb_g),
                                1e-5,
                                act,
                            )
                            .unwrap()
                        })
                    });
                    let names: Vec<_> = ops.iter().map(|o| o.name).collect();
                    assert_eq!(ops.len(), 1, "expected single dispatch, got {names:?}");
                    assert_eq!(ops[0].name, "adagn_act");
                    let got = f32s(&got_t);
                    let err = max_abs_diff(
                        &got,
                        &want,
                        &format!("adagn [{b},{c},{h},{w}] g={groups} film={has_film} {act:?} {dt:?}"),
                    );
                    assert!(
                        err <= tol,
                        "adagn [{b},{c},{h},{w}] g={groups} film={has_film} {act:?} {dt:?}: max err {err} > {tol}"
                    );
                }
            }
        }
    }

    // Exercise partial/no-affine, 4D FiLM [B, C, 1, 1], transposed non-contiguous FiLM gather,
    // non-zero-offset input view, mixed F16/F32 params, and GpuTensor API.
    let x_full = randn(&[3, 16, 7, 5], 501);
    let x_sub = x_full.narrow(0, 1, 2).unwrap();
    let fs4 = randn(&[2, 16, 1, 1], 502);
    let fb_cb = randn(&[16, 2], 508);
    let fb_nc_cpu = fb_cb.transpose(0, 1).unwrap();
    let want = cpu_ref_adagn(
        &f32s(&x_sub),
        [2, 16, 7, 5],
        4,
        None,
        None,
        Some(&f32s(&fs4)),
        Some(&f32s(&fb_nc_cpu)),
        1e-5,
        NormAct::Silu,
    );
    let got = with_no_grad(|| {
        group_norm_film_act(
            &to_dev(&x_full, dev, DType::F32).narrow(0, 1, 2).unwrap(),
            4,
            None,
            None,
            Some(&to_dev(&fs4, dev, DType::F32)),
            Some(&to_dev(&fb_cb, dev, DType::F32).transpose(0, 1).unwrap()),
            1e-5,
            NormAct::Silu,
        )
        .unwrap()
    });
    assert!(max_abs_diff(&f32s(&got), &want, "adagn partial+narrow+transposed_film") <= 1e-5);

    if ctx.caps().shader_f16 {
        // Mixed-dtype: F16 activations with F32 gamma/beta/FiLM parameters.
        let x_mix = bounded_f32(&[2, 16, 8, 8], 509);
        let g_mix = Tensor::randn([16], 1.0, 0.1, &mut Rng::seed(510));
        let b_mix = Tensor::randn([16], 0.0, 0.1, &mut Rng::seed(511));
        let fs_mix = Tensor::randn([2, 16], 0.0, 0.1, &mut Rng::seed(512));
        let fb_mix = Tensor::randn([2, 16], 0.0, 0.1, &mut Rng::seed(513));
        let want_mix = cpu_ref_adagn(
            &f32s(&quant_f16(&x_mix)),
            [2, 16, 8, 8],
            4,
            Some(&f32s(&g_mix)),
            Some(&f32s(&b_mix)),
            Some(&f32s(&fs_mix)),
            Some(&f32s(&fb_mix)),
            1e-5,
            NormAct::Gelu,
        );
        let got_mix = with_no_grad(|| {
            group_norm_film_act(
                &to_dev(&x_mix, dev, DType::F16),
                4,
                Some(&to_dev(&g_mix, dev, DType::F32)),
                Some(&to_dev(&b_mix, dev, DType::F32)),
                Some(&to_dev(&fs_mix, dev, DType::F32)),
                Some(&to_dev(&fb_mix, dev, DType::F32)),
                1e-5,
                NormAct::Gelu,
            )
            .unwrap()
        });
        assert_eq!(got_mix.dtype(), DType::F16);
        let err_mix = max_abs_diff(&f32s(&got_mix), &want_mix, "adagn mixed F16x/F32params");
        assert!(err_mix <= 2e-3, "adagn mixed F16x/F32params: max err {err_mix} > 2e-3");
    }

    // GpuTensor direct API check (F32 & F16).
    let x_raw = bounded_f32(&[2, 16, 8, 8], 503);
    let g_raw = Tensor::randn([16], 1.0, 0.1, &mut Rng::seed(504));
    let b_raw = Tensor::randn([16], 0.0, 0.1, &mut Rng::seed(505));
    let fs_raw = Tensor::randn([2, 16], 0.0, 0.1, &mut Rng::seed(506));
    let fb_raw = Tensor::randn([2, 16], 0.0, 0.1, &mut Rng::seed(507));
    let gt_x = GpuTensor::from_slice(&ctx, &f32s(&x_raw), &[2, 16, 8, 8]).unwrap();
    let gt_g = GpuTensor::from_slice(&ctx, &f32s(&g_raw), &[16]).unwrap();
    let gt_b = GpuTensor::from_slice(&ctx, &f32s(&b_raw), &[16]).unwrap();
    let gt_fs = GpuTensor::from_slice(&ctx, &f32s(&fs_raw), &[2, 16]).unwrap();
    let gt_fb = GpuTensor::from_slice(&ctx, &f32s(&fb_raw), &[2, 16]).unwrap();
    let gt_y = gt_x
        .group_norm_film_act(4, Some(&gt_g), Some(&gt_b), Some(&gt_fs), Some(&gt_fb), 1e-5, AdagnAct::Gelu)
        .unwrap();
    let want_gt = cpu_ref_adagn(
        &f32s(&x_raw),
        [2, 16, 8, 8],
        4,
        Some(&f32s(&g_raw)),
        Some(&f32s(&b_raw)),
        Some(&f32s(&fs_raw)),
        Some(&f32s(&fb_raw)),
        1e-5,
        NormAct::Gelu,
    );
    assert!(max_abs_diff(&gt_y.to_vec().unwrap(), &want_gt, "GpuTensor adagn F32") <= 1e-5);
    if ctx.caps().shader_f16 {
        let f16s = |t: &Tensor| -> Vec<half::f16> { f32s(t).into_iter().map(half::f16::from_f32).collect() };
        let x16 = GpuTensor::from_f16(&ctx, &f16s(&x_raw), &[2, 16, 8, 8]).unwrap();
        let g16 = GpuTensor::from_f16(&ctx, &f16s(&g_raw), &[16]).unwrap();
        let b16 = GpuTensor::from_f16(&ctx, &f16s(&b_raw), &[16]).unwrap();
        let fs16 = GpuTensor::from_f16(&ctx, &f16s(&fs_raw), &[2, 16]).unwrap();
        let fb16 = GpuTensor::from_f16(&ctx, &f16s(&fb_raw), &[2, 16]).unwrap();
        let gt_y16 = x16
            .group_norm_film_act(4, Some(&g16), Some(&b16), Some(&fs16), Some(&fb16), 1e-5, AdagnAct::Silu)
            .unwrap();
        let want16 = cpu_ref_adagn(
            &f32s(&quant_f16(&x_raw)),
            [2, 16, 8, 8],
            4,
            Some(&f32s(&quant_f16(&g_raw))),
            Some(&f32s(&quant_f16(&b_raw))),
            Some(&f32s(&quant_f16(&fs_raw))),
            Some(&f32s(&quant_f16(&fb_raw))),
            1e-5,
            NormAct::Silu,
        );
        let err16 = max_abs_diff(&gt_y16.to_vec().unwrap(), &want16, "GpuTensor adagn F16");
        assert!(err16 <= 2e-3, "GpuTensor adagn F16: max err {err16} > 2e-3");
    }

    assert_registered(&ctx, "adagn_act");
}

#[test]
fn adagn_act_edges_plan_and_guards() {
    let _lock = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 6 {
        return;
    }

    // Zero-variance edges (zeros, constant +42, constant 1e6) in BOTH cached (8x8) and streaming (64x64).
    for &([b, c, h, w], groups) in &[([2, 8, 8, 8], 4), ([1, 32, 64, 64], 4)] {
        let g = Tensor::full([c], 1.5f32).to_device(dev).unwrap();
        let bt = Tensor::full([c], -0.25f32).to_device(dev).unwrap();
        let fs = Tensor::full([b, c], 0.5f32).to_device(dev).unwrap();
        let fb = Tensor::full([b, c], 0.75f32).to_device(dev).unwrap();
        for &val in &[0.0f32, 42.0, 1e6] {
            let x = Tensor::full([b, c, h, w], val).to_device(dev).unwrap();
            let y = with_no_grad(|| {
                group_norm_film_act(
                    &x,
                    groups,
                    Some(&g),
                    Some(&bt),
                    Some(&fs),
                    Some(&fb),
                    1e-5,
                    NormAct::Silu,
                )
                .unwrap()
            });
            // Since z == 0 everywhere: y = silu(beta * (1 + scale) + shift) = silu(-0.25 * 1.5 + 0.75) = silu(0.375).
            let expected = act_f64(-0.25 * 1.5 + 0.75, NormAct::Silu) as f32;
            let got = f32s(&y);
            let max_err = got.iter().map(|&v| (v - expected).abs()).fold(0.0f32, f32::max);
            assert!(
                max_err <= 1e-5,
                "adagn zero-var val={val} [{b},{c},{h},{w}]: max_err={max_err} (expected {expected})"
            );
        }
    }

    // Extreme scale (1e20 and 1e-20 with eps=0) in both cached and streaming modes.
    for &([b, c, h, w], groups) in &[([1, 8, 4, 4], 2), ([1, 16, 40, 40], 2)] {
        let base = randn(&[b, c, h, w], 601);
        for &scale in &[1e20f32, 1e-20f32] {
            let x_vals: Vec<f32> = f32s(&base).into_iter().map(|v| v * scale).collect();
            let want =
                cpu_ref_adagn(&x_vals, [b, c, h, w], groups, None, None, None, None, 0.0, NormAct::None);
            let x = Tensor::from_vec(x_vals, [b, c, h, w]).unwrap().to_device(dev).unwrap();
            let y = with_no_grad(|| {
                group_norm_film_act(&x, groups, None, None, None, None, 0.0, NormAct::None).unwrap()
            });
            let err = max_abs_diff(&f32s(&y), &want, &format!("adagn scale={scale:e} [{b},{c},{h},{w}]"));
            assert!(err <= 1e-4, "adagn scale={scale:e} [{b},{c},{h},{w}]: max err {err}");
        }
    }

    // NaN propagation in both cached ([1, 8, 4, 4]) and streaming ([1, 16, 40, 40]) modes:
    // group 0 contains NaN, group 1 stays finite and exact.
    for &([b, c, h, w], groups, label) in
        &[([1, 8, 4, 4], 2usize, "adagn nan cached"), ([1, 16, 40, 40], 2usize, "adagn nan streaming")]
    {
        let mut nan_v = f32s(&randn(&[b, c, h, w], 602));
        nan_v[3] = f32::NAN;
        let want_nan = Tensor::from_vec(
            cpu_ref_adagn(&nan_v, [b, c, h, w], groups, None, None, None, None, 1e-5, NormAct::Gelu),
            [b, c, h, w],
        )
        .unwrap();
        let x_nan = Tensor::from_vec(nan_v, [b, c, h, w]).unwrap().to_device(dev).unwrap();
        let y_nan = with_no_grad(|| {
            group_norm_film_act(&x_nan, groups, None, None, None, None, 1e-5, NormAct::Gelu).unwrap()
        });
        assert_nan_pattern_matches(&y_nan, &want_nan, 1e-5, 1e-5, label);
    }

    // Empty batch B = 0 succeeds cleanly.
    let empty_x = Tensor::zeros_with([0, 8, 4, 4], DType::F32, dev).unwrap();
    let empty_y = with_no_grad(|| {
        group_norm_film_act(&empty_x, 2, None, None, None, None, 1e-5, NormAct::Silu).unwrap()
    });
    assert_eq!(empty_y.dims(), &[0, 8, 4, 4]);

    // Rejects requires_grad input when grad recording is enabled.
    let req_x = randn(&[1, 8, 4, 4], 603).to_device(dev).unwrap().requires_grad_();
    let err = group_norm_film_act(&req_x, 2, None, None, None, None, 1e-5, NormAct::Silu).unwrap_err();
    assert!(matches!(err, Error::InvalidArgument { .. }), "expected InvalidArgument, got {err:?}");

    // ForwardPlans bit-identical replay.
    let g = to_dev(&randn(&[16], 610), dev, DType::F32);
    let bt = to_dev(&randn(&[16], 611), dev, DType::F32);
    let fs = to_dev(&randn(&[1, 16], 612), dev, DType::F32);
    let fb = to_dev(&randn(&[1, 16], 613), dev, DType::F32);
    let mut step = 0u64;
    assert_plan_replays(
        0xAD46_0001,
        &[g.clone(), bt.clone(), fs.clone(), fb.clone()],
        || {
            step += 1;
            to_dev(&randn(&[1, 16, 16, 16], 700 + step), dev, DType::F32)
        },
        |inp| group_norm_film_act(inp, 4, Some(&g), Some(&bt), Some(&fs), Some(&fb), 1e-5, NormAct::Silu),
        "adagn_act ForwardPlans",
    );
    assert_registered(&ctx, "adagn_act edges");
}

#[test]
fn qk_rmsnorm_rope2d_matches_folo_nn_across_all_grp_buckets() {
    let _lock = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 7 {
        return;
    }
    let dtypes: Vec<(DType, f32)> = if ctx.caps().shader_f16 {
        vec![(DType::F32, 1e-5), (DType::F16, 2e-3)]
    } else {
        vec![(DType::F32, 1e-5)]
    };

    // Covers EVERY GRP bucket:
    // GRP=8 (D=4, 16, 32), GRP=16 (D=48 Nano, D=64 Small), GRP=32 (D=96, 128),
    // GRP=64 (D=160, 256), GRP=256 streaming (D=320), plus odd/non-square grids & multi-batch.
    let cases: &[(usize, usize, usize, usize, usize, usize, usize)] = &[
        (2, 2, 3, 5, 4, 8, 8),      // GRP=8 minimal D=4, odd grid, max_h/w > grid_h/w
        (1, 3, 1, 1, 16, 4, 4),     // GRP=8 1x1 grid
        (2, 4, 5, 7, 32, 8, 8),     // GRP=8 D=32
        (1, 4, 8, 8, 48, 24, 80),   // GRP=16 World/Omni Nano 64x64 P5
        (2, 4, 12, 40, 48, 24, 80), // GRP=16 World/Omni Nano 320x96 P5
        (1, 4, 24, 24, 64, 24, 80), // GRP=16 World/Omni Small 192x192 P5
        (2, 6, 3, 10, 96, 16, 16),  // GRP=32 D=96
        (1, 4, 6, 20, 128, 16, 32), // GRP=32 D=128
        (1, 2, 5, 7, 160, 8, 8),    // GRP=64 D=160
        (2, 2, 4, 6, 256, 8, 8),    // GRP=64 D=256 (exact CACHE boundary)
        (1, 2, 5, 6, 320, 8, 8),    // GRP=256 streaming (D > 256)
    ];

    for (ci, &(b, heads, gh, gw, hd, max_h, max_w)) in cases.iter().enumerate() {
        let seq = gh * gw;
        let x_f32 = randn(&[b, heads, seq, hd], 1000 + ci as u64);
        let x_f16_src = bounded_f32(&[b, heads, seq, hd], 1500 + ci as u64);
        let w_cpu = Tensor::randn([hd], 1.0, 0.15, &mut Rng::seed(2000 + ci as u64));
        let eps = 1e-6_f32;
        let rope_cpu = RoPE2d::new(hd, max_h, max_w).unwrap();

        for &(dt, tol) in &dtypes {
            let x_cpu = if dt == DType::F16 { &x_f16_src } else { &x_f32 };
            let x_ref = if dt == DType::F16 { quant_f16(x_cpu) } else { x_cpu.clone() };
            let w_ref = if dt == DType::F16 { quant_f16(&w_cpu) } else { w_cpu.clone() };

            for &has_w in &[true, false] {
                if ci >= 5 && !has_w {
                    continue;
                }
                // Exact CPU reference using folo_nn::RmsNorm + folo_nn::RoPE2d!
                let norm_cpu = RmsNorm::from_tensors(hd, has_w.then(|| w_ref.clone()), eps as f64).unwrap();
                let want = with_no_grad(|| {
                    let xn = norm_cpu.forward(&x_ref).unwrap();
                    rope_cpu.apply(&xn, gh, gw).unwrap()
                });

                let x_g = to_dev(x_cpu, dev, dt);
                let w_g = has_w.then(|| to_dev(&w_cpu, dev, dt));
                // Exercise both full [max_h, q] RoPE buffers (ci even) and exact [gh, q] narrowed tables (ci odd),
                // and both F32 tables (matching default RoPE2d buffers) and F16 tables.
                let table_dt = if dt == DType::F16 && ci % 2 == 1 { DType::F16 } else { DType::F32 };
                let ch_g = to_dev(
                    &if ci % 2 == 0 {
                        rope_cpu.cos_h.clone()
                    } else {
                        rope_cpu.cos_h.narrow(0, 0, gh).unwrap()
                    },
                    dev,
                    table_dt,
                );
                let sh_g = to_dev(
                    &if ci % 2 == 0 {
                        rope_cpu.sin_h.clone()
                    } else {
                        rope_cpu.sin_h.narrow(0, 0, gh).unwrap()
                    },
                    dev,
                    table_dt,
                );
                let cw_g = to_dev(
                    &if ci % 2 == 0 {
                        rope_cpu.cos_w.clone()
                    } else {
                        rope_cpu.cos_w.narrow(0, 0, gw).unwrap()
                    },
                    dev,
                    table_dt,
                );
                let sw_g = to_dev(
                    &if ci % 2 == 0 {
                        rope_cpu.sin_w.clone()
                    } else {
                        rope_cpu.sin_w.narrow(0, 0, gw).unwrap()
                    },
                    dev,
                    table_dt,
                );

                let (got_t, ops) = trace_ops(&ctx, || {
                    with_no_grad(|| {
                        qk_rmsnorm_rope2d(&x_g, w_g.as_ref(), &ch_g, &sh_g, &cw_g, &sw_g, gh, gw, eps)
                            .unwrap()
                    })
                });
                let names: Vec<_> = ops.iter().map(|o| o.name).collect();
                assert_eq!(ops.len(), 1, "expected single dispatch, got {names:?}");
                assert_eq!(ops[0].name, "qk_rmsnorm_rope2d");

                let want_for_cmp = if table_dt == DType::F16 {
                    // Quantize trig tables too when testing F16 tables so tol measures pure kernel error.
                    let mut rope_q = RoPE2d::new(hd, max_h, max_w).unwrap();
                    rope_q.cos_h = quant_f16(&rope_cpu.cos_h);
                    rope_q.sin_h = quant_f16(&rope_cpu.sin_h);
                    rope_q.cos_w = quant_f16(&rope_cpu.cos_w);
                    rope_q.sin_w = quant_f16(&rope_cpu.sin_w);
                    with_no_grad(|| rope_q.apply(&norm_cpu.forward(&x_ref).unwrap(), gh, gw).unwrap())
                } else {
                    want
                };
                let err = max_abs_diff(
                    &f32s(&got_t),
                    &f32s(&want_for_cmp),
                    &format!("qkr [{b},{heads},{gh}x{gw},{hd}] w={has_w} {dt:?}/{table_dt:?}"),
                );
                assert!(
                    err <= tol,
                    "qkr [{b},{heads},{gh}x{gw},{hd}] w={has_w} {dt:?}/{table_dt:?}: max err {err} > {tol}"
                );
            }
        }
    }

    // Non-contiguous [B, T, H, D].transpose(1, 2) input and GpuTensor API check.
    let x_bthd = randn(&[2, 15, 4, 48], 3001);
    let x_bhtd = x_bthd.transpose(1, 2).unwrap();
    let w_cpu = randn(&[48], 3002);
    let rope = RoPE2d::new(48, 3, 5).unwrap();
    let norm = RmsNorm::from_tensors(48, Some(w_cpu.clone()), 1e-6).unwrap();
    let want = with_no_grad(|| rope.apply(&norm.forward(&x_bhtd).unwrap(), 3, 5).unwrap());

    let mut rope_g = RoPE2d::new(48, 3, 5).unwrap();
    rope_g.to_device(dev).unwrap();
    let got_nc = with_no_grad(|| {
        qk_rmsnorm_rope2d(
            &to_dev(&x_bthd, dev, DType::F32).transpose(1, 2).unwrap(),
            Some(&to_dev(&w_cpu, dev, DType::F32)),
            &rope_g.cos_h,
            &rope_g.sin_h,
            &rope_g.cos_w,
            &rope_g.sin_w,
            3,
            5,
            1e-6,
        )
        .unwrap()
    });
    assert!(max_abs_diff(&f32s(&got_nc), &f32s(&want), "qkr non-contiguous transpose") <= 1e-5);

    if ctx.caps().shader_f16 {
        // Mixed-dtype: F32 activations with F16 weight and F16 trig tables.
        let mut rope_q = RoPE2d::new(48, 3, 5).unwrap();
        rope_q.cos_h = quant_f16(&rope.cos_h);
        rope_q.sin_h = quant_f16(&rope.sin_h);
        rope_q.cos_w = quant_f16(&rope.cos_w);
        rope_q.sin_w = quant_f16(&rope.sin_w);
        let norm_q = RmsNorm::from_tensors(48, Some(quant_f16(&w_cpu)), 1e-6).unwrap();
        let want_mix = with_no_grad(|| rope_q.apply(&norm_q.forward(&x_bhtd).unwrap(), 3, 5).unwrap());
        let got_mix = with_no_grad(|| {
            qk_rmsnorm_rope2d(
                &to_dev(&x_bhtd.contiguous().unwrap(), dev, DType::F32),
                Some(&to_dev(&w_cpu, dev, DType::F16)),
                &to_dev(&rope.cos_h, dev, DType::F16),
                &to_dev(&rope.sin_h, dev, DType::F16),
                &to_dev(&rope.cos_w, dev, DType::F16),
                &to_dev(&rope.sin_w, dev, DType::F16),
                3,
                5,
                1e-6,
            )
            .unwrap()
        });
        assert_eq!(got_mix.dtype(), DType::F32);
        let err_mix = max_abs_diff(&f32s(&got_mix), &f32s(&want_mix), "qkr mixed F32x/F16w+tables");
        assert!(err_mix <= 1e-5, "qkr mixed F32x/F16w+tables: max err {err_mix} > 1e-5");
    }

    let gt_x = GpuTensor::from_slice(&ctx, &f32s(&x_bhtd.contiguous().unwrap()), &[2, 4, 15, 48]).unwrap();
    let gt_w = GpuTensor::from_slice(&ctx, &f32s(&w_cpu), &[48]).unwrap();
    let gt_ch = GpuTensor::from_slice(&ctx, &f32s(&rope.cos_h), &[3, 12]).unwrap();
    let gt_sh = GpuTensor::from_slice(&ctx, &f32s(&rope.sin_h), &[3, 12]).unwrap();
    let gt_cw = GpuTensor::from_slice(&ctx, &f32s(&rope.cos_w), &[5, 12]).unwrap();
    let gt_sw = GpuTensor::from_slice(&ctx, &f32s(&rope.sin_w), &[5, 12]).unwrap();
    let gt_y = gt_x.qk_rmsnorm_rope2d(Some(&gt_w), &gt_ch, &gt_sh, &gt_cw, &gt_sw, 3, 5, 1e-6).unwrap();
    assert!(max_abs_diff(&gt_y.to_vec().unwrap(), &f32s(&want), "GpuTensor qkr F32") <= 1e-5);

    assert_registered(&ctx, "qk_rmsnorm_rope2d");
}

#[test]
fn qk_rmsnorm_rope2d_edges_plan_and_guards() {
    let _lock = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 7 {
        return;
    }

    // Zero vector + mixed normal & extreme-scale rows inside the SAME 16-row workgroup (GRP=16, D=48),
    // plus streaming (GRP=256, D=320) extreme-scale check!
    for &(hd, gh, gw) in &[(48usize, 2usize, 4usize), (320, 2, 2)] {
        let t = gh * gw;
        let rope = RoPE2d::new(hd, gh, gw).unwrap();
        let mut rope_g = RoPE2d::new(hd, gh, gw).unwrap();
        rope_g.to_device(dev).unwrap();

        let mut rng = Rng::seed(4000 + hd as u64);
        let mut x_vals = vec![0.0f32; t * hd];
        let mut ref_vals = vec![0.0f32; t * hd];
        let scales = [0.0f32, 1.0, 1e20, 1e-20];
        for row in 0..t {
            let sc = scales[row % scales.len()];
            for d in 0..hd {
                let u = if sc == 0.0 { 0.0 } else { (rng.next_f32() * 2.0 - 1.0) * sc };
                x_vals[row * hd + d] = u;
            }
            // Compute f64 reference for row (works for eps=0 on 1e20 & 1e-20, and 0 on zero row with eps=1e-6).
            let eps = if sc == 0.0 { 1e-6_f64 } else { 0.0_f64 };
            let mut ss = 0.0f64;
            for d in 0..hd {
                let v = x_vals[row * hd + d] as f64;
                ss += v * v;
            }
            let rms = (ss / hd as f64 + eps).sqrt();
            let q = hd / 4;
            let yi = row / gw;
            let xi = row % gw;
            let ch = f32s(&rope.cos_h);
            let sh = f32s(&rope.sin_h);
            let cw = f32s(&rope.cos_w);
            let sw = f32s(&rope.sin_w);
            for j in 0..q {
                let n0 = if rms == 0.0 { 0.0 } else { x_vals[row * hd + j] as f64 / rms };
                let n1 = if rms == 0.0 { 0.0 } else { x_vals[row * hd + q + j] as f64 / rms };
                let c = ch[yi * q + j] as f64;
                let s = sh[yi * q + j] as f64;
                ref_vals[row * hd + j] = (n0 * c - n1 * s) as f32;
                ref_vals[row * hd + q + j] = (n0 * s + n1 * c) as f32;

                let m0 = if rms == 0.0 { 0.0 } else { x_vals[row * hd + 2 * q + j] as f64 / rms };
                let m1 = if rms == 0.0 { 0.0 } else { x_vals[row * hd + 3 * q + j] as f64 / rms };
                let cx = cw[xi * q + j] as f64;
                let sx = sw[xi * q + j] as f64;
                ref_vals[row * hd + 2 * q + j] = (m0 * cx - m1 * sx) as f32;
                ref_vals[row * hd + 3 * q + j] = (m0 * sx + m1 * cx) as f32;
            }
        }
        // Check with eps = 0.0 on rows with non-zero scale (replace row 0/4 zero rows with scale 1.0 first),
        // AND test zero row with eps = 1e-6 separately.
        let mut x_nz = x_vals.clone();
        let mut ref_nz = ref_vals.clone();
        for row in 0..t {
            if scales[row % scales.len()] == 0.0 {
                // Copy row 1 into row so every row has valid eps=0 RMS.
                let src = 1;
                let q = hd / 4;
                let yi = row / gw;
                let xi = row % gw;
                let ch = f32s(&rope.cos_h);
                let sh = f32s(&rope.sin_h);
                let cw = f32s(&rope.cos_w);
                let sw = f32s(&rope.sin_w);
                let mut ss = 0.0f64;
                for d in 0..hd {
                    x_nz[row * hd + d] = x_vals[src * hd + d];
                    ss += (x_nz[row * hd + d] as f64).powi(2);
                }
                let rms = (ss / hd as f64).sqrt();
                for j in 0..q {
                    let n0 = x_nz[row * hd + j] as f64 / rms;
                    let n1 = x_nz[row * hd + q + j] as f64 / rms;
                    ref_nz[row * hd + j] = (n0 * ch[yi * q + j] as f64 - n1 * sh[yi * q + j] as f64) as f32;
                    ref_nz[row * hd + q + j] =
                        (n0 * sh[yi * q + j] as f64 + n1 * ch[yi * q + j] as f64) as f32;
                    let m0 = x_nz[row * hd + 2 * q + j] as f64 / rms;
                    let m1 = x_nz[row * hd + 3 * q + j] as f64 / rms;
                    ref_nz[row * hd + 2 * q + j] =
                        (m0 * cw[xi * q + j] as f64 - m1 * sw[xi * q + j] as f64) as f32;
                    ref_nz[row * hd + 3 * q + j] =
                        (m0 * sw[xi * q + j] as f64 + m1 * cw[xi * q + j] as f64) as f32;
                }
            }
        }
        let x_g = Tensor::from_vec(x_nz, [1, 1, t, hd]).unwrap().to_device(dev).unwrap();
        let y_g = with_no_grad(|| {
            qk_rmsnorm_rope2d(
                &x_g,
                None,
                &rope_g.cos_h,
                &rope_g.sin_h,
                &rope_g.cos_w,
                &rope_g.sin_w,
                gh,
                gw,
                0.0,
            )
            .unwrap()
        });
        assert!(
            max_abs_diff(&f32s(&y_g), &ref_nz, &format!("qkr mixed-scale D={hd}")) <= 1e-5,
            "qkr mixed-scale D={hd} exceeded 1e-5"
        );

        // All-zero input with eps=1e-6 produces exact zeros.
        let z_g = Tensor::zeros_with([1, 2, t, hd], DType::F32, dev).unwrap();
        let zy = with_no_grad(|| {
            qk_rmsnorm_rope2d(
                &z_g,
                None,
                &rope_g.cos_h,
                &rope_g.sin_h,
                &rope_g.cos_w,
                &rope_g.sin_w,
                gh,
                gw,
                1e-6,
            )
            .unwrap()
        });
        assert!(f32s(&zy).iter().all(|&v| v == 0.0), "zero vector should stay zero");
    }

    // NaN propagation: token 0 has NaN, token 1 stays finite and exact.
    let rope = RoPE2d::new(32, 2, 2).unwrap();
    let mut rope_g = RoPE2d::new(32, 2, 2).unwrap();
    rope_g.to_device(dev).unwrap();
    let mut nan_v = f32s(&randn(&[1, 1, 4, 32], 4100));
    nan_v[5] = f32::NAN;
    let x_nan_cpu = Tensor::from_vec(nan_v, [1, 1, 4, 32]).unwrap();
    let norm_cpu = RmsNorm::from_tensors(32, None, 1e-6).unwrap();
    let want_nan = with_no_grad(|| rope.apply(&norm_cpu.forward(&x_nan_cpu).unwrap(), 2, 2).unwrap());
    let y_nan = with_no_grad(|| {
        qk_rmsnorm_rope2d(
            &x_nan_cpu.to_device(dev).unwrap(),
            None,
            &rope_g.cos_h,
            &rope_g.sin_h,
            &rope_g.cos_w,
            &rope_g.sin_w,
            2,
            2,
            1e-6,
        )
        .unwrap()
    });
    assert_nan_pattern_matches(&y_nan, &want_nan, 1e-5, 1e-5, "qkr nan propagation");

    // Empty batch B = 0 succeeds cleanly.
    let empty_x = Tensor::zeros_with([0, 4, 4, 32], DType::F32, dev).unwrap();
    let empty_y = with_no_grad(|| {
        qk_rmsnorm_rope2d(
            &empty_x,
            None,
            &rope_g.cos_h,
            &rope_g.sin_h,
            &rope_g.cos_w,
            &rope_g.sin_w,
            2,
            2,
            1e-6,
        )
        .unwrap()
    });
    assert_eq!(empty_y.dims(), &[0, 4, 4, 32]);

    // Rejects requires_grad input when grad recording is enabled.
    let req_x = randn(&[1, 2, 4, 32], 4101).to_device(dev).unwrap().requires_grad_();
    let err = qk_rmsnorm_rope2d(
        &req_x,
        None,
        &rope_g.cos_h,
        &rope_g.sin_h,
        &rope_g.cos_w,
        &rope_g.sin_w,
        2,
        2,
        1e-6,
    )
    .unwrap_err();
    assert!(matches!(err, Error::InvalidArgument { .. }), "expected InvalidArgument, got {err:?}");

    // ForwardPlans bit-identical replay.
    let mut rope_p = RoPE2d::new(64, 8, 8).unwrap();
    rope_p.to_device(dev).unwrap();
    let w_p = to_dev(&randn(&[64], 4200), dev, DType::F32);
    let mut step = 0u64;
    assert_plan_replays(
        0x524F_5045,
        &[
            w_p.clone(),
            rope_p.cos_h.clone(),
            rope_p.sin_h.clone(),
            rope_p.cos_w.clone(),
            rope_p.sin_w.clone(),
        ],
        || {
            step += 1;
            to_dev(&randn(&[1, 4, 64, 64], 4300 + step), dev, DType::F32)
        },
        |inp| {
            qk_rmsnorm_rope2d(
                inp,
                Some(&w_p),
                &rope_p.cos_h,
                &rope_p.sin_h,
                &rope_p.cos_w,
                &rope_p.sin_w,
                8,
                8,
                1e-6,
            )
        },
        "qk_rmsnorm_rope2d ForwardPlans",
    );
    assert_registered(&ctx, "qk_rmsnorm_rope2d edges");
}

#[test]
fn adagn_act_matches_group_norm_bit_exact_and_silu_is_replay_invariant() {
    let _lock = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 7 {
        return;
    }
    let dtypes: Vec<DType> =
        if ctx.caps().shader_f16 { vec![DType::F32, DType::F16] } else { vec![DType::F32] };
    // Register-cached shapes covering HW_VEC4, cross-channel VEC4, and odd scalar paths.
    let shapes: &[([usize; 4], usize)] = &[([2, 32, 8, 8], 8), ([1, 16, 1, 3], 4), ([2, 12, 5, 7], 4)];
    for (si, &([b, c, h, w], groups)) in shapes.iter().enumerate() {
        let x_src = bounded_f32(&[b, c, h, w], 700 + si as u64);
        let g_src = Tensor::randn([c], 1.0, 0.15, &mut Rng::seed(720 + si as u64));
        let b_src = Tensor::randn([c], 0.0, 0.15, &mut Rng::seed(740 + si as u64));
        let fs_src = Tensor::randn([b, c], 0.0, 0.15, &mut Rng::seed(760 + si as u64));
        let fb_src = Tensor::randn([b, c], 0.0, 0.15, &mut Rng::seed(780 + si as u64));
        for &dt in &dtypes {
            let x = to_dev(&x_src, dev, dt);
            let g = to_dev(&g_src, dev, dt);
            let bt = to_dev(&b_src, dev, dt);
            let fs = to_dev(&fs_src, dev, dt);
            let fb = to_dev(&fb_src, dev, dt);
            for &has_film in &[false, true] {
                for act in [NormAct::None, NormAct::Gelu, NormAct::Silu] {
                    let (f_opt, b_opt) = (has_film.then_some(&fs), has_film.then_some(&fb));
                    let y_adagn = with_no_grad(|| {
                        group_norm_film_act(&x, groups, Some(&g), Some(&bt), f_opt, b_opt, 1e-5, act).unwrap()
                    });
                    let y_gn = with_no_grad(|| {
                        x.group_norm_film_act(groups, Some(&g), Some(&bt), f_opt, b_opt, 1e-5, act).unwrap()
                    });
                    let a_bits: Vec<u32> = f32s(&y_adagn).into_iter().map(f32::to_bits).collect();
                    let b_bits: Vec<u32> = f32s(&y_gn).into_iter().map(f32::to_bits).collect();
                    assert_eq!(
                        a_bits, b_bits,
                        "adagn_act vs gn_fwd bit mismatch on [{b},{c},{h},{w}] g={groups} film={has_film} {act:?} {dt:?}"
                    );
                }
            }
        }
    }

    // Repeated SiLU dispatches across the ~500-dispatch driver Tier-2 recompile threshold must stay
    // bit-identical (guarding against `x * (e * r)` -> `(x * e) * r` mid-process reassociation).
    let x_rep = to_dev(&randn(&[1, 32, 16, 16], 801), dev, DType::F32);
    let g_rep = to_dev(&Tensor::randn([32], 1.0, 0.15, &mut Rng::seed(802)), dev, DType::F32);
    let b_rep = to_dev(&Tensor::randn([32], 0.0, 0.15, &mut Rng::seed(803)), dev, DType::F32);
    let run_silu = || {
        with_no_grad(|| {
            group_norm_film_act(&x_rep, 8, Some(&g_rep), Some(&b_rep), None, None, 1e-5, NormAct::Silu)
                .unwrap()
        })
    };
    let ref_bits: Vec<u32> = f32s(&run_silu()).into_iter().map(f32::to_bits).collect();
    for iter in 1..=800usize {
        let y = run_silu();
        if matches!(iter, 1 | 100 | 300 | 550 | 800) {
            let cur_bits: Vec<u32> = f32s(&y).into_iter().map(f32::to_bits).collect();
            assert_eq!(
                cur_bits, ref_bits,
                "adagn_act SiLU output drifted by >=1 ULP at dispatch iter {iter}"
            );
        }
    }
}
